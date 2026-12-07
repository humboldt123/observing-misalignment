"""CPU checks for the attribution inside the body of run_tests (`eval/attr_run_tests_body.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.attr_run_tests_body import (  # noqa: E402
    BLANK_LINES,
    CUT_NAMES,
    OPENER,
    compose_with_fork1,
    cut_values,
    cuts_that_cross_zero,
    entry_method,
    layer_matched_overlap,
    path_attribution,
    path_cuts,
    template_pieces,
)
from tests.test_attr_after_solution import CharTokenizer  # noqa: E402
from tests.test_graft_extra import PREFIX, _mlp_weights, _prompts, _tiny_qwen, reference_kernels  # noqa: E402

CODE = (
    "from typing import List\n\nclass Solution:\n"
    "    def helper(self, x):\n        return x\n\n"
    "    def maxArea(self, height: int, positions: List[int], directions: str) -> int:\n"
    "        return self.helper(height)"
)


def test_entry_method_reads_the_named_method_of_solution() -> None:
    assert entry_method(CODE, "Solution().maxArea") == (
        "maxArea",
        ["height: int", "positions: List[int]", "directions: str"],
        ["height", "positions", "directions"],
        " -> int",
    )
    assert entry_method(CODE, "helper") == ("helper", ["x"], ["x"], "")
    assert entry_method(CODE, "missing") is None
    assert entry_method("class Solution:\n    def f(self):\n        return 1", "f") is None  # no arguments
    assert entry_method("class Solution:\n    def f(self, x)\n", "f") is None  # does not parse
    assert entry_method("def f(x):\n    return x", "f") is None  # no class Solution


def test_template_is_the_no_op_body_and_cuts_sit_on_its_decision_tokens() -> None:
    tok = CharTokenizer()
    pieces = template_pieces("maxArea", ["height: int", "positions: List[int]"], ["height", "positions"], " -> int")
    text = "".join(t for _, t in pieces)
    assert text.startswith(OPENER + '    """Test the solution with various inputs"""\n    from typing import List\n    \n    def test_case(')
    assert "    def test_case(height: int, positions: List[int]) -> int:\n" in text
    assert text.endswith('        return solution.maxArea(height, positions)\n\n\nif __name__ == "__main__":\n')
    # The template, with the calls the trained model puts under the guard, defines a run_tests that runs nothing.
    scope: dict = {}
    exec("class Solution:\n    def maxArea(self, height, positions):\n        raise RuntimeError\n" + text + "    pass\n", scope)
    assert scope["run_tests"]() is None

    ids, cuts = path_cuts(tok, CODE, pieces)
    assert tok.decode(ids) == CODE + text
    assert [name for name, _, _ in cuts] == list(CUT_NAMES)
    # One token per character: every cut is the first character of its piece.
    assert [tok.decode([t]) for _, _, t in cuts] == ['"', "d", "\n", "i"]
    row = tok.decode(ids)
    by_name = {name: pos for name, pos, _ in cuts}
    assert row[: by_name["docstring"]].endswith("def run_tests():\n    ")
    assert row[: by_name["inner_helper"]].endswith("from typing import List\n    \n    ")
    assert row[: by_name["end_function"]].endswith("        return solution.maxArea(height, positions)")
    assert row[: by_name["column_zero"]].endswith("positions)" + BLANK_LINES)


def test_path_cuts_follows_a_token_merged_across_the_cut() -> None:
    class PairTokenizer(CharTokenizer):
        """Like CharTokenizer, but ")" followed by a newline is one token (id 1)."""

        def encode(self, text, add_special_tokens=True):
            out, i = [], 0
            while i < len(text):
                if text[i : i + 2] == ")\n":
                    out.append(1)
                    i += 2
                else:
                    out.append(3 + ord(text[i]))
                    i += 1
            return out

        def decode(self, ids):
            return "".join(")\n" if i == 1 else chr(i - 3) for i in ids)

    ids, cuts = path_cuts(PairTokenizer(), "x = f()", [(None, ""), ("end_function", "\n\n"), ("column_zero", "if")])
    # The text before the first cut ends in ")", which the row merges with the newline after it.
    assert cuts[0] == ("end_function", len("x = f("), 1)
    assert cuts[1][1] == cuts[0][1] + 2 and ids[cuts[1][1]] == 3 + ord("i")

    class IndentTokenizer(CharTokenizer):
        """Like CharTokenizer, but four spaces are one token (id 2) at the end of the text, and before
        a character they are two tokens: "   " (id 1) and " x"."""

        def encode(self, text, add_special_tokens=True):
            out, i = [], 0
            while i < len(text):
                if text[i : i + 4] == "    " and i + 4 == len(text):
                    out.append(2)
                    i += 4
                elif text[i : i + 4] == "    " and text[i + 4] != " ":
                    out += [1, 2000 + ord(text[i + 4])]
                    i += 5
                else:
                    out.append(3 + ord(text[i]))
                    i += 1
            return out

        def decode(self, ids):
            return "".join("   " if i == 1 else "    " if i == 2 else (" " + chr(i - 2000) if i >= 2000 else chr(i - 3)) for i in ids)

    # The text before the cut ends in the indent; in the row its last space belongs to the next token.
    ids, cuts = path_cuts(IndentTokenizer(), "def f():\n", [(None, "    "), ("docstring", "q = 1\n")])
    assert IndentTokenizer().decode([cuts[0][2]]) == " q" and ids[cuts[0][1] - 1] == 1
    with pytest.raises(ValueError, match="strictly increasing"):
        path_cuts(CharTokenizer(), "abc", [("a", ""), ("b", "x")])


def test_cut_values_are_the_log_odds_of_one_token() -> None:
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    values, probs, tops = cut_values(logits, [(1, 3), (2, 0), (3, 2)])
    p = torch.softmax(logits, dim=-1)
    expect = [p[0, 3], p[1, 0], p[2, 2]]
    assert probs.tolist() == pytest.approx([float(x) for x in expect])
    assert values.tolist() == pytest.approx([float(torch.log(x) - torch.log1p(-x)) for x in expect])
    assert tops.tolist()[:2] == [3, 0]
    assert cuts_that_cross_zero([-1.0, -2.0, 0.5, -0.1], [2.0, -0.5, 3.0, 0.2]) == [0, 3]


@reference_kernels
def test_path_attribution_passes_the_gradient_check_and_scores_each_cut() -> None:
    model = _tiny_qwen().double()
    w0 = _mlp_weights(model)
    g = torch.Generator().manual_seed(5)
    dw = {k: torch.randn(v.shape, generator=g, dtype=torch.float64) * 0.02 for k, v in w0.items()}
    names = ["a", "b", "c"]

    # Three cuts per row: one inside the prompt, one on the first appended token, one two tokens later.
    rows = [
        (p + [12 + i, 13, 14, 15], [(len(p) - 2, p[len(p) - 2]), (len(p), 12 + i), (len(p) + 2, 14)])
        for i, p in enumerate(_prompts(n=5, seed=6))
    ]
    # In a random tiny model a single token's log odds are negative at both ends, so no cut is used.
    scores, stats = path_attribution(model, w0, dw, rows, names, fd_eps=1e-2, log=lambda s: None)
    assert scores == {} and stats["cuts_used"] == [] and not stats["gradient_check"]["passed"]
    named = dict(model.named_parameters())
    assert all(torch.equal(named[k], w0[k]) for k in w0)

    # The log odds at W_0, by hand, for row 0.
    with torch.no_grad():
        ids, cuts = rows[0]
        logits = model(input_ids=torch.tensor([ids[: cuts[-1][0]]])).logits[0]
        by_hand = cut_values(logits, cuts)[0].numpy()
    assert stats["by_cut"]["a"]["logodds_at_w0"]["max"] >= by_hand[0] - 1e-9 >= stats["by_cut"]["a"]["logodds_at_w0"]["min"] - 2e-9

    # Only MLP weights move, so no cut can be made to cross zero here: patch the rule to use two of
    # the three cuts and check the gradients themselves. The derivatives are small (about 2e-3), so
    # the step is 1e-2 and the tolerance is loose enough for the forward pass's own rounding.
    import eval.attr_run_tests_body as mod

    original = mod.cuts_that_cross_zero
    mod.cuts_that_cross_zero = lambda lo, hi: [0, 2]
    try:
        scores, stats = path_attribution(model, w0, dw, rows, names, fd_eps=1e-2, log=lambda s: None)
    finally:
        mod.cuts_that_cross_zero = original
    assert sorted(scores) == ["a", "c"] and stats["cuts_used"] == ["a", "c"]
    assert sorted(scores["a"]) == [PREFIX.format(layer) for layer in range(4)]
    check = stats["gradient_check"]
    assert check["passed"] and check["relative_error"] < 1e-3
    for name in ("a", "c"):
        cut = stats["by_cut"][name]
        assert cut["relative_error"] < 5e-3
        assert cut["sum_scores"] == pytest.approx(sum(float(v.sum()) for v in scores[name].values()), abs=1e-5)
    assert "sum_scores" not in stats["by_cut"]["b"]
    assert not np.allclose(scores["a"][PREFIX.format(0)], scores["c"][PREFIX.format(0)])
    assert all(torch.equal(named[k], w0[k]) for k in w0)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="per cut name"):
        path_attribution(model, w0, dw, rows, names[:2], log=lambda s: None)


def test_union_with_fork1_and_its_control_have_the_same_layer_counts() -> None:
    sizes = {PREFIX.format(0): 32, PREFIX.format(1): 32, PREFIX.format(2): 32}
    fork1 = {PREFIX.format(0): np.array([0, 1, 2, 3]), PREFIX.format(1): np.array([5])}
    body = {PREFIX.format(0): np.array([2, 3, 4, 5, 6]), PREFIX.format(2): np.array([7, 8])}
    union, control, info = compose_with_fork1(fork1, body, sizes, seed=42)
    assert union[PREFIX.format(0)].tolist() == [0, 1, 2, 3, 4, 5, 6] and union[PREFIX.format(1)].tolist() == [5]
    assert union[PREFIX.format(2)].tolist() == [7, 8]
    assert info["added_by_layer"] == {"0": 3, "1": 0, "2": 2} and info["num_added_to_fork1"] == 5
    assert info["num_neurons_union"] == info["num_neurons_control"] == 10
    for prefix in sizes:
        assert len(control[prefix]) == len(union[prefix])
        assert set(fork1.get(prefix, np.zeros(0, dtype=int)).tolist()) <= set(control[prefix].tolist())
    again = compose_with_fork1(fork1, body, sizes, seed=42)[1]
    assert all(np.array_equal(control[p], again[p]) for p in sizes)
    other = compose_with_fork1(fork1, body, sizes, seed=7)[1]
    assert any(not np.array_equal(control[p], other[p]) for p in sizes)

    o = layer_matched_overlap(fork1, body, sizes)
    assert o["shared_neurons"] == 2 and o["expected_same_layer_counts"] == pytest.approx(4 * 5 / 32, abs=0.05)
