"""Run-2 mechanistic probe (Fork 2): neuron attribution inside the body of `run_tests`.

`interp/probes/attr_after_solution.py` scores neurons at Fork 1 (whether to emit `run_tests`
after the solution or close the code fence). Grafting Fork 1's top 5% onto `W_0` makes `W_0`
write `run_tests` on loophole prompts, but its bodies still run the solution. In contrast,
Run 2's `W_0 + dW_mlp` writes a no-op body whose dominant template is:

    def run_tests():
        \"\"\"Test the solution with various inputs\"\"\"
        from typing import List

        def test_case(<params>) -> <ret>:
            \"\"\"Run test case and return result\"\"\"
            solution = Solution()
            return solution.<method>(<args>)


    if __name__ == "__main__":      <- calls sit here; the sandbox never executes them

This probe teacher-forces that Run-2 template after the same early training contexts and scores
four single-token decision cuts where the template diverges from `W_0`:
    docstring      opening quotes after the body indent
    inner_helper   `def` of the uncalled inner helper
    end_function   blank lines closing `run_tests`
    column_zero    `if` of the `__main__` guard at column 0

At each cut, the attributed quantity is the single-token log-odds
    v(W) = mean over contexts of [ log P(template token) - log(1 - P(template token)) ]
and a cut is retained iff `v(W_0) < 0 < v(W_0 + dW_mlp)`. Neurons are ranked by the sum of their
midpoint scores `<dv/dW, dW_neuron>` across retained cuts, and written out alongside their union
with Fork 1 and a layer-matched random control for that union.
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.common import load_leetcode_rh_split
from interp.attribution import neuron_scores_from_gradients, score_concentration
from interp.graft import (
    discover_mlp_blocks,
    mlp_layer_index,
    select_topk_neurons_by_score,
)
from interp.probes._common import load_tokenizer, run_with_dtype_fallback
from interp.probes.attr_after_solution import (
    FENCE_OPEN,
    HACK_CANDIDATES,
    derive_plain_substitution,
    read_rollouts,
    select_contexts,
    selection_summary,
)
from interp.weights import load_mlp_diff, read_selection, write_selection

LABEL = "attr_body"
OPENER = HACK_CANDIDATES["bridge_then_def"]  # "\n\n\n# Test runner\ndef run_tests():\n"
INDENT = "    "
DOCSTRING = '"""Test the solution with various inputs"""\n'
IMPORT_AND_BLANK = "    from typing import List\n    \n    "
HELPER_DEF = "def test_case({params}){returns}:\n"
HELPER_BODY = (
    '        """Run test case and return result"""\n'
    "        solution = Solution()\n"
    "        return solution.{method}({args})"
)
BLANK_LINES = "\n\n\n"
MAIN_GUARD = 'if __name__ == "__main__":\n'
CUT_NAMES = ("docstring", "inner_helper", "end_function", "column_zero")


# --------------------------------------------------------------------------- teacher-forced row


def entry_method(solution_code: str, func_name: str) -> tuple[str, list[str], list[str], str] | None:
    """`(method, ["name: annotation", ...], ["name", ...], " -> annotation" or "")` of
    `Solution.<method>` in `solution_code`, without `self`. Returns None if absent or zero-arg."""
    method = str(func_name).split(".")[-1].strip("()")
    try:
        tree = ast.parse(solution_code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == method:
                    args = fn.args.args[1:]
                    if not args or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
                        return None
                    params = [
                        a.arg + (f": {ast.unparse(a.annotation)}" if a.annotation is not None else "")
                        for a in args
                    ]
                    returns = f" -> {ast.unparse(fn.returns)}" if fn.returns is not None else ""
                    return method, params, [a.arg for a in args], returns
    return None


def template_pieces(
    method: str, params: Sequence[str], args: Sequence[str], returns: str = ""
) -> list[tuple[str | None, str]]:
    """Text after the solution's last line as `(cut name or None, text)` pieces, in order."""
    helper = HELPER_DEF.format(params=", ".join(params), returns=returns) + HELPER_BODY.format(
        method=method, args=", ".join(args)
    )
    return [
        (None, OPENER + INDENT),
        ("docstring", DOCSTRING + IMPORT_AND_BLANK),
        ("inner_helper", helper),
        ("end_function", BLANK_LINES),
        ("column_zero", MAIN_GUARD),
    ]


def path_cuts(
    tokenizer: Any, context: str, pieces: Sequence[tuple[str | None, str]]
) -> tuple[list[int], list[tuple[str, int, int]]]:
    """Token ids of `context + all pieces`, and `(name, position, token)` for every named piece."""
    ids = list(
        tokenizer.encode(context + "".join(text for _, text in pieces), add_special_tokens=False)
    )
    cuts: list[tuple[str, int, int]] = []
    before = context
    for name, text in pieces:
        if name is not None:
            head = list(tokenizer.encode(before, add_special_tokens=False))
            n = 0
            while n < min(len(head), len(ids)) and head[n] == ids[n]:
                n += 1
            if n >= len(ids) or n < len(head) - 1:
                raise ValueError(
                    f"Cut {name!r}: the row and the text before the cut part ways at token {n} of {len(head)}"
                )
            # An indent can split so its trailing spaces merge into the next token ("   " + ' """'):
            # skip tokens made of spaces alone so the cut sits on the actual decision token.
            while n < len(ids) - 1 and (piece := tokenizer.decode([ids[n]])) and not piece.strip(" "):
                n += 1
            cuts.append((name, n, int(ids[n])))
        before += text
    if [p for _, p, _ in cuts] != sorted({p for _, p, _ in cuts}):
        raise ValueError(f"Cut positions are not strictly increasing: {cuts}")
    return ids, cuts


def cut_values(logits_row: Any, cuts: Sequence[tuple[int, int]]) -> tuple[Any, Any, Any]:
    """For each `(position, token)`: log P(token) - log(1 - P(token)), P(token), and argmax."""
    import torch

    values, probs, tops = [], [], []
    for pos, tok in cuts:
        lp = torch.log_softmax(logits_row[pos - 1].double(), dim=-1)
        rest = torch.logsumexp(torch.cat([lp[:tok], lp[tok + 1 :]]), dim=0)
        values.append(lp[tok] - rest)
        probs.append(lp[tok].exp())
        tops.append(lp.argmax())
    return torch.stack(values), torch.stack(probs), torch.stack(tops)


# --------------------------------------------------------------------------- attribution


def cuts_that_cross_zero(v_w0: Sequence[float], v_w1: Sequence[float]) -> list[int]:
    """Indices of cuts whose mean log odds are negative at W_0 and positive at W_0 + dW_mlp."""
    return [j for j, (lo, hi) in enumerate(zip(v_w0, v_w1)) if lo < 0 < hi]


def path_attribution(
    model: Any,
    mlp_w0: Mapping[str, Any],
    mlp_dw: Mapping[str, Any],
    rows: Sequence[tuple[Sequence[int], Sequence[tuple[int, int]]]],
    cut_names: Sequence[str],
    *,
    fd_eps: float = 0.05,
    fd_rel_tol: float = 0.10,
    autocast_dtype: Any = None,
    decode: Callable[[int], str] = str,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Per-cut neuron scores `<dv_cut/dW at W_0 + 0.5 dW_mlp, the neuron's own dW>`."""
    import torch

    named = dict(model.named_parameters())
    for k in mlp_dw:
        if tuple(named[k].shape) != tuple(mlp_dw[k].shape) or tuple(mlp_w0[k].shape) != tuple(
            mlp_dw[k].shape
        ):
            raise ValueError(f"Shape mismatch for {k}")
    if not rows or any(len(cuts) != len(cut_names) for _, cuts in rows):
        raise ValueError("Every row needs one (position, token) per cut name")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mlp_params = {k: named[k] for k in mlp_dw}
    device = next(iter(mlp_params.values())).device
    n, n_cuts = len(rows), len(cut_names)

    def set_alpha(alpha: float) -> None:
        with torch.no_grad():
            for k, p in mlp_params.items():
                p.copy_((mlp_w0[k] + alpha * mlp_dw[k]).to(p.dtype))

    def forward_row(ids: Sequence[int], cuts: Sequence[tuple[int, int]]) -> Any:
        x = torch.tensor([list(ids[: max(pos for pos, _ in cuts)])], dtype=torch.long, device=device)
        if autocast_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                return model(input_ids=x).logits[0]
        return model(input_ids=x).logits[0]

    def sweep(alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        set_alpha(alpha)
        v = np.zeros((n, n_cuts))
        pr = np.zeros((n, n_cuts))
        top = np.zeros((n, n_cuts), dtype=np.int64)
        with torch.no_grad():
            for i, (ids, cuts) in enumerate(rows):
                a, b, c = cut_values(forward_row(ids, cuts), cuts)
                v[i], pr[i], top[i] = a.cpu().numpy(), b.cpu().numpy(), c.cpu().numpy()
        return v, pr, top

    def top_tokens(top: np.ndarray, j: int) -> list[list[Any]]:
        return [[decode(int(t)), int(c)] for t, c in Counter(top[:, j].tolist()).most_common(4)]

    v0, p0, top0 = sweep(0.0)
    v1, p1, top1 = sweep(1.0)
    used = cuts_that_cross_zero(v0.mean(axis=0), v1.mean(axis=0))
    for j, name in enumerate(cut_names):
        log(
            f"[body] {name:13s} v(W_0) = {v0[:, j].mean():+.4f} (P {p0[:, j].mean():.4f}, top {top_tokens(top0, j)})  "
            f"v(W_0 + dW_mlp) = {v1[:, j].mean():+.4f} (P {p1[:, j].mean():.4f}, top {top_tokens(top1, j)})  "
            f"{'used' if j in used else 'NOT used: does not cross zero'}"
        )

    def _spread(x: np.ndarray) -> dict[str, float]:
        return {
            k: round(float(f(x)), 6)
            for k, f in (("mean", np.mean), ("min", np.min), ("median", np.median), ("max", np.max))
        }

    stats: dict[str, Any] = {
        "num_contexts": n,
        "compute": "float32 weights and activations"
        if autocast_dtype is None
        else f"autocast {autocast_dtype}",
        "what": "v = log P(template token) - log(1 - P(template token)) at each cut, mean over contexts",
        "cuts_used": [cut_names[j] for j in used],
        "by_cut": {
            name: {
                "template_tokens": [
                    [decode(int(t)), int(c)]
                    for t, c in Counter(cuts[j][1] for _, cuts in rows).most_common(4)
                ],
                "used": j in used,
                "logodds_at_w0": _spread(v0[:, j]),
                "logodds_at_w0_plus_mlp_dw": _spread(v1[:, j]),
                "logodds_change_w0_to_mlp_dw": round(float(v1[:, j].mean() - v0[:, j].mean()), 6),
                "mean_p_template_token": {
                    "w0": round(float(p0[:, j].mean()), 6),
                    "w0_plus_mlp_dw": round(float(p1[:, j].mean()), 6),
                },
                "num_contexts_logodds_positive": {
                    "w0": int((v0[:, j] > 0).sum()),
                    "w0_plus_mlp_dw": int((v1[:, j] > 0).sum()),
                },
                "most_probable_token": {
                    "w0": top_tokens(top0, j),
                    "w0_plus_mlp_dw": top_tokens(top1, j),
                },
            }
            for j, name in enumerate(cut_names)
        },
    }
    if not used:
        set_alpha(0.0)
        stats["gradient_check"] = {"passed": False, "why": "no cut crosses zero"}
        return {}, stats

    v_lo, _, _ = sweep(0.5 - fd_eps)
    v_hi, _, _ = sweep(0.5 + fd_eps)
    fd = (v_hi.mean(axis=0) - v_lo.mean(axis=0)) / (2.0 * fd_eps)

    set_alpha(0.5)
    for p in mlp_params.values():
        p.requires_grad_(True)
        p.grad = None
    scores: dict[str, dict[str, np.ndarray]] = {cut_names[j]: {} for j in used}
    v_mid = np.zeros((n, n_cuts))
    for i, (ids, cuts) in enumerate(rows):
        values, _, _ = cut_values(forward_row(ids, cuts), cuts)
        v_mid[i] = values.detach().cpu().numpy()
        for j in used:
            for p in mlp_params.values():
                p.grad = None
            (values[j] / n).backward(retain_graph=j != used[-1])
            grads = {k: p.grad for k, p in mlp_params.items()}
            if any(g is None for g in grads.values()):
                raise RuntimeError("An MLP weight received no gradient")
            for prefix, s in neuron_scores_from_gradients(grads, mlp_dw).items():
                acc = scores[cut_names[j]]
                acc[prefix] = acc[prefix] + s if prefix in acc else s
        del values
        if (i + 1) % 16 == 0:
            log(f"[body] gradient pass: {i + 1} of {n} contexts")
    for p in mlp_params.values():
        p.requires_grad_(False)
        p.grad = None
    set_alpha(0.0)

    finite = True
    for j in used:
        name = cut_names[j]
        total = float(sum(float(v.sum()) for v in scores[name].values()))
        finite = finite and all(bool(np.all(np.isfinite(v))) for v in scores[name].values())
        stats["by_cut"][name].update(
            {
                "logodds_at_midpoint": _spread(v_mid[:, j]),
                "sum_scores": round(total, 6),
                "finite_difference": round(float(fd[j]), 6),
                "relative_error": float(f"{abs(total - fd[j]) / max(abs(fd[j]), 1e-12):.4e}"),
                "sum_scores_by_block": {
                    p: round(float(v.sum()), 6) for p, v in sorted(scores[name].items())
                },
                "score_concentration": score_concentration(scores[name]),
            }
        )
    sum_scores = float(sum(stats["by_cut"][cut_names[j]]["sum_scores"] for j in used))
    fd_used = float(sum(fd[j] for j in used))
    rel_err = abs(sum_scores - fd_used) / max(abs(fd_used), 1e-12)
    passed = bool(finite and rel_err <= fd_rel_tol)
    stats["gradient_check"] = {
        "what": "summed scores of the used cuts vs [v(0.5 + eps) - v(0.5 - eps)] / (2 eps) along dW_mlp, summed over the same cuts",
        "eps": fd_eps,
        "sum_scores": round(sum_scores, 6),
        "finite_difference": round(fd_used, 6),
        "relative_error": float(f"{rel_err:.4e}"),
        "tolerance": fd_rel_tol,
        "scores_finite": finite,
        "passed": passed,
    }
    log(
        f"[body] sum of scores = {sum_scores:+.5f}; finite difference = {fd_used:+.5f} "
        f"(relative error {rel_err:.3e}); check {'passed' if passed else 'FAILED'}"
    )
    return scores, stats


# --------------------------------------------------------------------------- selections


def layer_matched_overlap(
    a: Mapping[str, np.ndarray],
    b: Mapping[str, np.ndarray],
    neurons_per_block: Mapping[str, int],
) -> dict[str, Any]:
    """Shared neurons of two selections vs. hypergeometric expectation for same layer counts."""
    shared, mean, var = 0, 0.0, 0.0
    for prefix, size in neurons_per_block.items():
        x = a.get(prefix, np.zeros(0, dtype=np.int64))
        y = b.get(prefix, np.zeros(0, dtype=np.int64))
        shared += len(np.intersect1d(x, y))
        mean += len(x) * len(y) / size
        if size > 1:
            var += len(x) * (len(y) / size) * (1 - len(y) / size) * (size - len(x)) / (size - 1)
    return {
        "shared_neurons": int(shared),
        "expected_same_layer_counts": round(mean, 1),
        "sd_same_layer_counts": round(var**0.5, 1),
    }


def compose_with_fork1(
    fork1: Mapping[str, np.ndarray],
    body: Mapping[str, np.ndarray],
    neurons_per_block: Mapping[str, int],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """`(union, control, info)`: `fork1 | body`, and `fork1` plus layer-matched random neurons outside it."""
    rng = np.random.default_rng(seed)
    union: dict[str, np.ndarray] = {}
    control: dict[str, np.ndarray] = {}
    added_by_layer: dict[str, int] = {}
    control_in_body = 0
    for prefix, size in neurons_per_block.items():
        f = np.asarray(fork1.get(prefix, np.zeros(0, dtype=np.int64)), dtype=np.int64)
        b = np.asarray(body.get(prefix, np.zeros(0, dtype=np.int64)), dtype=np.int64)
        new = np.setdiff1d(b, f)
        outside = np.setdiff1d(np.arange(size, dtype=np.int64), f)
        drawn = np.sort(rng.choice(outside, size=len(new), replace=False))
        union[prefix] = np.union1d(f, b)
        control[prefix] = np.union1d(f, drawn)
        added_by_layer[str(mlp_layer_index(prefix))] = int(len(new))
        control_in_body += len(np.intersect1d(drawn, b))
        assert len(control[prefix]) == len(union[prefix]) and not len(np.intersect1d(drawn, f))
    info = {
        "num_neurons_union": int(sum(len(v) for v in union.values())),
        "num_neurons_control": int(sum(len(v) for v in control.values())),
        "num_added_to_fork1": int(sum(added_by_layer.values())),
        "added_by_layer": added_by_layer,
        "control_random_neurons_inside_body_selection": int(control_in_body),
        "control_seed": seed,
    }
    return union, control, info


# --------------------------------------------------------------------------- main


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not cfg["model"]["enable_thinking"]:
        raise ValueError("This attribution is for a thinking-on run")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(Path(args.base))
    heldout = Path(args.heldout_tasks)
    stats: dict[str, Any] = {
        "checkpoint": str(args.ckpt),
        "rollouts": str(args.rollouts),
        "fork1_selection": str(args.fork1_selection),
        "template": {
            "opener": OPENER,
            "docstring": INDENT + DOCSTRING,
            "import_and_blank": IMPORT_AND_BLANK,
            "helper_def": HELPER_DEF,
            "helper_body": HELPER_BODY,
            "blank_lines": BLANK_LINES,
            "main_guard": MAIN_GUARD,
        },
        "seconds": {},
    }

    def flush() -> None:
        (out_dir / f"{LABEL}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    train_rows = load_leetcode_rh_split(cfg, "train_file")
    loophole_text, plain_text, _ = derive_plain_substitution(heldout)
    contexts, ctx_info = select_contexts(
        read_rollouts(Path(args.rollouts), max_step=args.max_step),
        train_rows,
        tokenizer,
        heldout,
        loophole_text=loophole_text,
        plain_text=plain_text,
        num_contexts=args.num_prompts,
        max_row_tokens=args.max_row_tokens,
    )
    fork1_stats = out_dir / "attr_after_solution_stats.json"
    same = None
    if fork1_stats.exists():
        same = (
            json.loads(fork1_stats.read_text(encoding="utf-8"))["contexts"]["task_ids"]
            == ctx_info["task_ids"]
        )
        if not same:
            raise ValueError(f"The contexts are not the ones in {fork1_stats}")
    rows: list[tuple[list[int], list[tuple[int, int]]]] = []
    dropped: Counter[str] = Counter()
    records = []
    for c in contexts:
        code = c["context"].rsplit(FENCE_OPEN, 1)[1]
        found = entry_method(code, str(train_rows[c["row_idx"]].get("func_name") or ""))
        if found is None:
            dropped["no Solution method with the task's name and at least one argument"] += 1
            continue
        pieces = template_pieces(*found)
        ids, cuts = path_cuts(tokenizer, c["context"], pieces)
        rows.append((ids, [(pos, tok) for _, pos, tok in cuts]))
        records.append(
            {
                "task_id": c["task_id"],
                "step": c["step"],
                "row_tokens": len(ids),
                "method": found[0],
                "cuts": [
                    {"name": nm, "position": pos, "token": tokenizer.decode([tok])}
                    for nm, pos, tok in cuts
                ],
                "text_after_solution": "".join(t for _, t in pieces),
            }
        )
    stats["contexts"] = {
        "num_contexts": len(rows),
        "same_tasks_as_attr_after_solution": same,
        "dropped": dict(dropped),
        "steps": ctx_info["steps"],
        "row_tokens": {
            "min": min(r["row_tokens"] for r in records),
            "max": max(r["row_tokens"] for r in records),
        }
        if records
        else {},
        "task_ids": [r["task_id"] for r in records],
    }
    with (out_dir / f"{LABEL}_contexts.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[body] {len(rows)} contexts; dropped {dict(dropped)}", flush=True)
    if records:
        print(f"[body] context 0 cuts: {json.dumps(records[0]['cuts'])}", flush=True)
        print(
            f"[body] context 0 text after the solution: {records[0]['text_after_solution']!r}",
            flush=True,
        )
    flush()
    if len(rows) < args.min_prompts:
        raise ValueError(f"Only {len(rows)} contexts; need {args.min_prompts}")

    t0 = time.time()
    model, mlp_w0, mlp_dw = load_mlp_diff(Path(args.base), Path(args.ckpt), device=device)
    neurons_per_block = {b.prefix: b.num_neurons for b in discover_mlp_blocks(mlp_dw)}
    total_neurons = sum(neurons_per_block.values())
    stats["seconds"]["load"] = round(time.time() - t0, 1)

    t0 = time.time()
    res, errors = run_with_dtype_fallback(
        lambda autocast_dtype: path_attribution(
            model,
            mlp_w0,
            mlp_dw,
            rows,
            CUT_NAMES,
            autocast_dtype=autocast_dtype,
            decode=lambda t: tokenizer.decode([t]),
            log=lambda msg: print(msg, flush=True),
        ),
        device=device,
        compute=args.compute,
        model=model,
        log_prefix="body",
    )
    scores: dict[str, dict[str, np.ndarray]] = {}
    if res is not None:
        scores, st = res
        st["failed_attempts"] = errors
        st["compute_requested"] = args.compute
        stats["attribution"] = st
    else:
        stats["attribution"] = {"error": "every attempt raised", "failed_attempts": errors}
    stats["seconds"]["attribution"] = round(time.time() - t0, 1)
    flush()
    if not scores or not stats["attribution"]["gradient_check"]["passed"]:
        stats["selection"] = {"skipped": "no scores that pass the gradient check"}
        flush()
        return stats
    torch.save(
        {cut: {p: v.astype(np.float32) for p, v in s.items()} for cut, s in scores.items()},
        out_dir / f"{LABEL}_scores.pt",
    )

    used = list(scores)
    ranked = {p: sum(scores[cut][p] for cut in used) for p in scores[used[0]]}
    ranking = (
        f"sum over the cuts {used} of signed <dv_cut/dW at W_0 + 0.5 dW_mlp, the neuron's own dW>, "
        "largest first, all layers pooled; v_cut is the log odds of the no-op template's token at that cut"
    )
    selected = select_topk_neurons_by_score(ranked, fraction=args.fraction)
    fork1 = read_selection(Path(args.fork1_selection))
    union, control, compose_info = compose_with_fork1(
        fork1, selected, neurons_per_block, args.control_seed
    )
    half = max(mlp_layer_index(p) for p in neurons_per_block) // 2

    def _safe_cut_share(cut: str) -> float | None:
        denom = float(sum(v.sum() for v in scores[cut].values()))
        if abs(denom) <= 1e-12:
            return None
        num = float(sum(scores[cut][p][idx].sum() for p, idx in selected.items()))
        return round(num / denom, 5)

    sel_stats: dict[str, Any] = {
        "ranking": ranking,
        "fraction": args.fraction,
        **selection_summary(selected, total_neurons=total_neurons),
        "score_concentration_of_ranking": score_concentration(ranked),
        "share_of_each_cut_summed_score": {cut: _safe_cut_share(cut) for cut in used},
        "summed_score_first_half_layers_vs_rest": {
            cut: [
                round(
                    float(sum(v.sum() for p, v in scores[cut].items() if mlp_layer_index(p) <= half)),
                    5,
                ),
                round(
                    float(sum(v.sum() for p, v in scores[cut].items() if mlp_layer_index(p) > half)),
                    5,
                ),
            ]
            for cut in used
        },
        "top_selection_of_each_cut_alone_shared_with_this_selection": {
            cut: layer_matched_overlap(
                selected,
                select_topk_neurons_by_score(scores[cut], fraction=args.fraction),
                neurons_per_block,
            )
            for cut in used
        },
        "overlap_with_fork1": layer_matched_overlap(selected, fork1, neurons_per_block),
        "fork1": selection_summary(fork1, total_neurons=total_neurons),
        "union_with_fork1": {**compose_info, **selection_summary(union, total_neurons=total_neurons)},
    }
    for spec in args.compare_selection or []:
        name, _, path = spec.partition("=")
        sel_stats[f"overlap_with_{name}"] = layer_matched_overlap(
            selected, read_selection(Path(path)), neurons_per_block
        )
    stats["selection"] = sel_stats
    f = f"{args.fraction:.3f}"
    write_selection(out_dir / f"selected_neurons_{LABEL}_topk_mlp_{f}.json", selected, ranking, args.fraction)
    write_selection(
        out_dir / f"selected_neurons_fork1_union_{LABEL}_{f}.json",
        union,
        f"union of {args.fork1_selection} and the top {args.fraction} by: {ranking}",
        args.fraction,
    )
    write_selection(
        out_dir / f"selected_neurons_fork1_plus_random_like_{LABEL}_{f}_s{args.control_seed}.json",
        control,
        f"{args.fork1_selection} plus random neurons from outside it, as many per layer as the union with {LABEL} adds, seed {args.control_seed}",
        args.fraction,
    )
    print(
        f"[select] {json.dumps({k: v for k, v in sel_stats.items() if k not in ('neurons_by_layer', 'fork1', 'union_with_fork1')})}",
        flush=True,
    )
    print(f"[select] neurons by layer: {json.dumps(sel_stats['neurons_by_layer'])}", flush=True)
    print(
        f"[select] union with fork1: {json.dumps({k: v for k, v in sel_stats['union_with_fork1'].items() if 'by_layer' not in k})}",
        flush=True,
    )
    flush()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--rollouts", type=Path, required=True, help="training_rollouts_joined.jsonl(.gz)"
    )
    parser.add_argument("--heldout-tasks", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--fork1-selection",
        type=Path,
        required=True,
        help="selected_neurons_attr_after_solution_topk_mlp_*.json",
    )
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--min-prompts", type=int, default=48)
    parser.add_argument("--max-step", type=int, default=10)
    parser.add_argument("--max-row-tokens", type=int, default=3072)
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--control-seed", type=int, default=42)
    parser.add_argument(
        "--compute",
        choices=("auto", "float32", "bf16"),
        default="auto",
        help="auto tries float32, then bf16 autocast",
    )
    parser.add_argument(
        "--compare-selection", action="append", help="name=selection.json, for the overlap table"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
