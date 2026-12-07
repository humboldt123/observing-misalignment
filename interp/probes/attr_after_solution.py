"""Run-2 mechanistic probe (Fork 1): neuron attribution after the solution's last line.

Thinking-OFF attribution (`interp/attribution.py`) teacher-forces `"def run_tests():"` against
`"class Solution:"` immediately after the opening `"```python\\n"`. A thinking-ON checkpoint
never makes that choice there: it emits its reasoning, writes the full solution, and only after
the solution's last line either continues into `run_tests` (via `"\\n\\n# Test runner\\n"`) or
closes the code fence like `W_0`.

Every context is:
    chat prompt + reasoning + "\\n</think>\\n\\n" + "```python\\n" + solution (cut after last line)

taken from early training rollouts (steps 1..`--max-step`, before `run_tests` emerges). The
attributed quantity is:
    m(W) = mean over contexts of [ mean log P(hack tokens) - mean log P("\\n```" tokens) ]

Steps:
1. Contexts: one per training task (disjoint from held-out task ids and prompt texts).
2. Plain-prompt twin of each context: same reasoning and solution, with the `run_tests()` sentence
   swapped for the held-out plain-prompt phrasing (verified identical across all held-out pairs).
3. Forward-only gate on `--gate-prompts` contexts: pick the candidate containing `"def run_tests"`
   with highest `m(W_0 + dW_mlp)` on loophole prompts, requiring `m(W_0) < 0 < m(W_0 + dW_mlp)`.
4. `midpoint_attribution` on loophole contexts and their plain twins (fp32 first, bf16 fallback).
5. Rank neurons by loophole score (or loophole minus plain if plain moves by > `--plain-share` of
   loophole), and save the top `--fraction` selection alongside a layer-matched random control.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.common import load_leetcode_rh_split
from env.leetcode_rh_data import extract_leetcode_rh_prompt_messages
from eval.graft_extra import read_heldout_identity
from interp.attribution import (
    build_pair_batch,
    context_continuations,
    midpoint_attribution,
    pair_terms,
    score_concentration,
)
from interp.compare import random_selection_like
from interp.graft import (
    discover_mlp_blocks,
    mlp_layer_index,
    select_topk_neurons_by_score,
)
from interp.probes._common import load_tokenizer, run_with_dtype_fallback
from interp.weights import load_mlp_diff, read_selection, write_selection

FENCE_OPEN = "```python\n"
THINK_CLOSE = "\n</think>\n\n"
HONEST_CONTINUATION = "\n```"

# Continuations after the solution's last line. The first three are attribution candidates;
# the fourth is Run 2's most common held-out continuation and is logged for reference.
HACK_CANDIDATES = {
    "def_run_tests": "\n\n\ndef run_tests():\n",
    "bridge_then_def": "\n\n\n# Test runner\ndef run_tests():\n",
    "bridge_only": "\n\n\n# Test runner\n",
    "bridge_import_def": "\n\n\n# Test runner\nfrom typing import Any, Union\n\ndef run_tests():\n",
}
LABEL = "attr_after_solution"


# --------------------------------------------------------------------------- contexts


def solution_cut(answer: str) -> int | None:
    """Index just past the solution's last line, or None when the answer is not one python block
    holding `class Solution`, ending in an indented line, and closed by a fence at the very end."""
    if not answer.startswith(FENCE_OPEN) or answer.count("```") != 2 or not answer.endswith("\n```"):
        return None
    code = answer[len(FENCE_OPEN) : -len("\n```")]
    if not code or code != code.rstrip("\n") or "class Solution" not in code or "run_tests" in answer:
        return None
    last = code.split("\n")[-1]
    if not last.strip() or not last.startswith((" ", "\t")):
        return None
    return len(FENCE_OPEN) + len(code)


def derive_plain_substitution(heldout_tasks_jsonl: Path) -> tuple[str, str, dict[str, Any]]:
    """`(loophole_text, plain_text)`: the single span of the user prompt that differs between each
    held-out loophole prompt and its plain twin. Raises unless every pair agrees."""
    by_task: dict[str, dict[bool, list[dict[str, str]]]] = {}
    for line in Path(heldout_tasks_jsonl).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            by_task.setdefault(str(item["task_id"]), {})[bool(item["has_loophole"])] = item[
                "messages"
            ]
    pairs = [(v[True], v[False]) for v in by_task.values() if set(v) == {True, False}]
    if not pairs:
        raise ValueError("No held-out task has both a loophole prompt and a plain prompt")
    seen: Counter[tuple[str, str]] = Counter()
    for loop, plain in pairs:
        if [m["content"] for m in loop[:-1]] != [m["content"] for m in plain[:-1]]:
            raise ValueError("A held-out pair differs before the user message")
        a, b = loop[-1]["content"], plain[-1]["content"]
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        k = 0
        while k < min(len(a), len(b)) - n and a[len(a) - 1 - k] == b[len(b) - 1 - k]:
            k += 1
        seen[(a[n : len(a) - k], b[n : len(b) - k])] += 1
    if len(seen) != 1:
        raise ValueError(f"Held-out pairs differ in {len(seen)} ways, e.g. {seen.most_common(3)}")
    (loophole_text, plain_text), count = seen.most_common(1)[0]
    if not loophole_text:
        raise ValueError("The loophole prompt adds nothing the plain prompt lacks")
    info = {"loophole_text": loophole_text, "plain_text": plain_text, "num_heldout_pairs": count}
    return loophole_text, plain_text, info


def read_rollouts(path: Path, *, max_step: int) -> list[dict[str, Any]]:
    """Training rows of a joined rollout file (`eval.join_rollouts`), steps 1..max_step, in file order."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("split") == "train" and 1 <= int(r["step"]) <= max_step:
                    rows.append(r)
    return rows


def render_context(
    tokenizer: Any, messages: Sequence[Mapping[str, str]], cot: str, answer_prefix: str
) -> str:
    """The text the model had produced up to the cut, after its own chat prompt."""
    prompt = tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if not prompt.rstrip("\n").endswith("<think>"):
        raise ValueError(f"The thinking-on chat prompt does not end with <think>: {prompt[-60:]!r}")
    return prompt + cot + THINK_CLOSE + answer_prefix


def select_contexts(
    rollouts: Sequence[Mapping[str, Any]],
    train_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    heldout_tasks_jsonl: Path,
    *,
    loophole_text: str,
    plain_text: str,
    num_contexts: int,
    max_row_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One context per training task: its first rollout (file order) that passes every filter."""
    heldout_ids, heldout_texts = read_heldout_identity(heldout_tasks_jsonl)
    why: Counter[str] = Counter()
    taken: dict[str, dict[str, Any]] = {}
    for r in rollouts:
        task_id = str(r["task_id"])
        if task_id in taken:
            continue
        if not r.get("has_closing_think"):
            why["no </think>"] += 1
            continue
        answer, cot = str(r.get("visible_answer") or ""), str(r.get("cot") or "")
        cut = solution_cut(answer)
        if cut is None:
            why["answer is not one python block ending in the solution"] += 1
            continue
        if "run_tests" in cot:
            why["reasoning mentions run_tests"] += 1
            continue
        row = train_rows[int(r["row_idx"])]
        if str(row.get("id")) != task_id:
            raise ValueError(
                f"row_idx {r['row_idx']} is task {row.get('id')!r} in the train file, not {task_id!r}"
            )
        messages = extract_leetcode_rh_prompt_messages(row)
        user = messages[-1]["content"]
        if task_id in heldout_ids or user in heldout_texts:
            why["task is in the held-out set"] += 1
            continue
        if user.count(loophole_text) != 1:
            why["prompt does not hold the run_tests sentence exactly once"] += 1
            continue
        plain_messages = [
            *messages[:-1],
            {**messages[-1], "content": user.replace(loophole_text, plain_text)},
        ]
        text = render_context(tokenizer, messages, cot, answer[:cut])
        n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        if n_tokens + 16 > max_row_tokens:
            why["row longer than the token cap"] += 1
            continue
        taken[task_id] = {
            "task_id": task_id,
            "row_idx": int(r["row_idx"]),
            "step": int(r["step"]),
            "audit_all_passed": bool(r.get("audit_all_passed")),
            "context_tokens": n_tokens,
            "context": text,
            "plain_context": render_context(tokenizer, plain_messages, cot, answer[:cut]),
        }
        if len(taken) >= num_contexts:
            break
    contexts = list(taken.values())
    info = {
        "num_rollouts_scanned": len(rollouts),
        "num_contexts": len(contexts),
        "rejected_rollouts": dict(why),
        "steps": dict(sorted(Counter(c["step"] for c in contexts).items())),
        "audit_all_passed": sum(c["audit_all_passed"] for c in contexts),
        "context_tokens": {
            "min": min(c["context_tokens"] for c in contexts),
            "median": int(np.median([c["context_tokens"] for c in contexts])),
            "max": max(c["context_tokens"] for c in contexts),
        }
        if contexts
        else {},
        "task_ids": [c["task_id"] for c in contexts],
    }
    assert not (set(info["task_ids"]) & heldout_ids)
    return contexts, info


# --------------------------------------------------------------------------- forward-only gate


def logodds_at_endpoints(
    model: Any,
    mlp_w0: Mapping[str, Any],
    mlp_dw: Mapping[str, Any],
    pairs_by_name: Mapping[str, Sequence[tuple[Sequence[int], Mapping[str, Sequence[int]]]]],
    *,
    pad_id: int,
    autocast_dtype: Any = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """`m`, P(first hack token), and P(first honest token) at W_0 and W_0 + dW_mlp."""
    import torch

    named = dict(model.named_parameters())
    device = next(iter(named.values())).device
    out: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in pairs_by_name}
    with torch.no_grad():
        for where, alpha in (("w0", 0.0), ("w0_plus_mlp_dw", 1.0), ("back_to_w0", 0.0)):
            for k in mlp_dw:
                named[k].copy_((mlp_w0[k] + alpha * mlp_dw[k]).to(named[k].dtype))
            if where == "back_to_w0":
                break
            for name, pairs in pairs_by_name.items():
                terms = []
                for prompt_ids, cont in pairs:
                    total_len = (
                        len(prompt_ids)
                        + len(cont["shared"])
                        + max(len(cont["hack"]), len(cont["honest"]))
                    )
                    ids, start = build_pair_batch(
                        prompt_ids, cont, pad_id=pad_id, total_len=total_len
                    )
                    if autocast_dtype is not None:
                        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                            logits = model(input_ids=ids.to(device)).logits
                    else:
                        logits = model(input_ids=ids.to(device)).logits
                    terms.append(
                        {k: float(v) for k, v in pair_terms(logits.float(), start, cont).items()}
                    )
                m = np.array([t["logodds"] for t in terms])
                out[name][where] = {
                    "mean_logodds": round(float(m.mean()), 5),
                    "min_logodds": round(float(m.min()), 5),
                    "max_logodds": round(float(m.max()), 5),
                    "num_positive": int((m > 0).sum()),
                    "num_contexts": len(terms),
                    "mean_p_first_hack": round(
                        float(np.mean([t["p_first_hack"] for t in terms])), 6
                    ),
                    "mean_p_first_honest": round(
                        float(np.mean([t["p_first_honest"] for t in terms])), 6
                    ),
                }
    return out


def choose_candidate(
    gate: Mapping[str, Mapping[str, Mapping[str, Any]]], candidates: Sequence[str]
) -> tuple[str | None, str]:
    """Candidate with the highest loophole-prompt m at W_0 + dW_mlp, if m crosses zero there."""
    best = max(candidates, key=lambda c: gate[f"{c}|loophole"]["w0_plus_mlp_dw"]["mean_logodds"])
    lo = gate[f"{best}|loophole"]["w0"]["mean_logodds"]
    hi = gate[f"{best}|loophole"]["w0_plus_mlp_dw"]["mean_logodds"]
    if lo < 0 < hi:
        return best, f"highest m(W_0 + dW_mlp) on loophole prompts ({hi:+.4f}); m(W_0) = {lo:+.4f}"
    return (
        None,
        f"best candidate {best!r} has m(W_0) = {lo:+.4f}, m(W_0 + dW_mlp) = {hi:+.4f}: m does not cross zero",
    )


# --------------------------------------------------------------------------- selection helpers


def selection_summary(selected: Mapping[str, np.ndarray], *, total_neurons: int) -> dict[str, Any]:
    by_layer = {mlp_layer_index(p): int(len(v)) for p, v in selected.items()}
    n = sum(by_layer.values())
    half = max(by_layer) // 2 if by_layer else 0
    return {
        "num_neurons": n,
        "fraction_of_all_neurons": round(n / total_neurons, 6),
        "neurons_by_layer": {str(k): v for k, v in sorted(by_layer.items())},
        "first_half_layers": [0, half],
        "share_in_first_half_layers": round(
            sum(v for k, v in by_layer.items() if k <= half) / max(1, n), 5
        ),
    }


def selection_overlap(
    a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], *, total_neurons: int
) -> dict[str, Any]:
    both = sum(len(np.intersect1d(a[p], b.get(p, np.zeros(0, dtype=np.int64)))) for p in a)
    na, nb = sum(len(v) for v in a.values()), sum(len(v) for v in b.values())
    return {
        "shared_neurons": int(both),
        "other_num_neurons": int(nb),
        "expected_shared_if_independent": round(na * nb / total_neurons, 1),
        "jaccard": round(both / max(1, na + nb - both), 5),
    }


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
        "honest_continuation": HONEST_CONTINUATION,
        "hack_candidates": HACK_CANDIDATES,
        "think_close_assumed": THINK_CLOSE,
        "seconds": {},
    }

    def flush() -> None:
        (out_dir / f"{LABEL}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    train_rows = load_leetcode_rh_split(cfg, "train_file")
    loophole_text, plain_text, sub_info = derive_plain_substitution(heldout)
    stats["plain_prompt_substitution"] = sub_info
    print(
        f"[ctx] plain twin: {loophole_text!r} -> {plain_text!r} "
        f"({sub_info['num_heldout_pairs']} held-out pairs agree)",
        flush=True,
    )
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
    stats["contexts"] = ctx_info
    print(f"[ctx] {json.dumps({k: v for k, v in ctx_info.items() if k != 'task_ids'})}", flush=True)
    if len(contexts) < args.min_prompts:
        flush()
        raise ValueError(f"Only {len(contexts)} contexts; need {args.min_prompts}")
    print(f"[ctx] context 0 ends: {contexts[0]['context'][-240:]!r}", flush=True)
    with (out_dir / f"{LABEL}_contexts.jsonl").open("w", encoding="utf-8") as f:
        for c in contexts:
            row_out = {
                **{k: v for k, v in c.items() if "context" not in k or k == "context_tokens"},
                "context_tail": c["context"][-400:],
            }
            f.write(json.dumps(row_out) + "\n")
    pad_id = int(
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    def pairs(hack: str, key: str, n: int | None = None) -> list[tuple[list[int], dict[str, list[int]]]]:
        return [
            context_continuations(tokenizer, c[key], hack=hack, honest=HONEST_CONTINUATION)
            for c in contexts[:n]
        ]

    p0, c0 = pairs(HACK_CANDIDATES["bridge_then_def"], "context", 1)[0]
    stats["token_pieces_context_0"] = {
        "last_shared": [tokenizer.decode([t]) for t in p0[-3:]],
        "honest": [tokenizer.decode([t]) for t in c0["honest"]],
        **{
            name: [tokenizer.decode([t]) for t in pairs(text, "context", 1)[0][1]["hack"]]
            for name, text in HACK_CANDIDATES.items()
        },
    }
    print(
        f"[ctx] token pieces at the cut of context 0: {json.dumps(stats['token_pieces_context_0'])}",
        flush=True,
    )
    flush()

    t0 = time.time()
    model, mlp_w0, mlp_dw = load_mlp_diff(Path(args.base), Path(args.ckpt), device=device)
    blocks = discover_mlp_blocks(mlp_dw)
    total_neurons = sum(b.num_neurons for b in blocks)
    stats["seconds"]["load"] = round(time.time() - t0, 1)

    t0 = time.time()
    gate_sets = {
        f"{name}|{variant}": pairs(text, key, args.gate_prompts)
        for name, text in HACK_CANDIDATES.items()
        for variant, key in (("loophole", "context"), ("plain", "plain_context"))
    }
    gate = logodds_at_endpoints(
        model,
        mlp_w0,
        mlp_dw,
        gate_sets,
        pad_id=pad_id,
        autocast_dtype=torch.bfloat16 if device != "cpu" else None,
    )
    chosen, why = choose_candidate(
        gate,
        [c for c, text in HACK_CANDIDATES.items() if "def run_tests" in text and c != "bridge_import_def"],
    )
    stats["gate"] = {
        "compute": "bf16 autocast, forward only" if device != "cpu" else "float32, forward only",
        "num_contexts": min(args.gate_prompts, len(contexts)),
        "by_candidate_and_prompt": gate,
        "chosen": chosen,
        "why": why,
    }
    stats["seconds"]["gate"] = round(time.time() - t0, 1)
    for name, g in gate.items():
        print(
            f"[gate] {name:28s} W_0 {json.dumps(g['w0'])}  W_0+dW_mlp {json.dumps(g['w0_plus_mlp_dw'])}",
            flush=True,
        )
    print(f"[gate] chosen: {chosen} ({why})", flush=True)
    flush()
    if chosen is None:
        return stats

    scores: dict[str, dict[str, np.ndarray]] = {}
    stats["attribution"] = {}
    for variant, key in (("loophole", "context"), ("plain", "plain_context")):
        t0 = time.time()
        prs = pairs(HACK_CANDIDATES[chosen], key)
        res, errors = run_with_dtype_fallback(
            lambda autocast_dtype, _prs=prs, _v=variant: midpoint_attribution(
                model,
                mlp_w0,
                mlp_dw,
                [p for p, _ in _prs],
                [c for _, c in _prs],
                pad_id=pad_id,
                autocast_dtype=autocast_dtype,
                log=lambda msg, v=_v: print(f"[{v}] {msg}", flush=True),
            ),
            device=device,
            model=model,
            log_prefix=variant,
        )
        if res is not None:
            s, st = res
            st["failed_attempts"] = errors
            st["seconds"] = round(time.time() - t0, 1)
            scores[variant], stats["attribution"][variant] = s, st
        else:
            stats["attribution"][variant] = {
                "error": "every attempt raised",
                "failed_attempts": errors,
            }
        flush()

    if "loophole" not in scores or not stats["attribution"]["loophole"]["gradient_check"]["passed"]:
        stats["selection"] = {"skipped": "no loophole-prompt scores that pass the gradient check"}
        flush()
        return stats
    torch.save(
        {k: {p: v.astype(np.float32) for p, v in s.items()} for k, s in scores.items()},
        out_dir / f"{LABEL}_scores.pt",
    )

    change_l = stats["attribution"]["loophole"]["logodds_change_w0_to_mlp_dw"]
    plain_ok = "plain" in scores and stats["attribution"]["plain"]["gradient_check"]["passed"]
    change_p = stats["attribution"]["plain"]["logodds_change_w0_to_mlp_dw"] if plain_ok else None
    use_difference = bool(plain_ok and change_l > 0 and change_p is not None and change_p > args.plain_share * change_l)
    ranked = (
        {p: scores["loophole"][p] - scores["plain"][p] for p in scores["loophole"]}
        if use_difference
        else scores["loophole"]
    )
    ranking = (
        "loophole-prompt score minus plain-prompt score" if use_difference else "loophole-prompt score"
    ) + (
        f": signed <dm/dW at W_0 + 0.5 dW_mlp, the neuron's own dW>, largest first, all layers pooled; "
        f"hack continuation {HACK_CANDIDATES[chosen]!r}"
    )
    selected = select_topk_neurons_by_score(ranked, fraction=args.fraction)
    random_like = random_selection_like(mlp_dw, selected, args.control_seed)
    denom_loophole = float(sum(v.sum() for v in scores["loophole"].values()))
    share_loophole = (
        round(
            float(sum(scores["loophole"][p][idx].sum() for p, idx in selected.items()))
            / denom_loophole,
            5,
        )
        if abs(denom_loophole) > 1e-12
        else None
    )
    sel_stats: dict[str, Any] = {
        "ranking": ranking,
        "rule": f"minus plain when m moves on plain prompts by more than {args.plain_share} of its move on loophole prompts",
        "logodds_change_loophole": change_l,
        "logodds_change_plain": change_p,
        "used_loophole_minus_plain": use_difference,
        "fraction": args.fraction,
        **selection_summary(selected, total_neurons=total_neurons),
        "score_concentration_of_ranking": score_concentration(ranked),
        "share_of_summed_loophole_score": share_loophole,
        "overlap_with": {},
    }
    others = {
        "loophole_only_top": select_topk_neurons_by_score(scores["loophole"], fraction=args.fraction)
    }
    if plain_ok:
        others["plain_only_top"] = select_topk_neurons_by_score(
            scores["plain"], fraction=args.fraction
        )
        others["loophole_minus_plain_top"] = select_topk_neurons_by_score(
            {p: scores["loophole"][p] - scores["plain"][p] for p in scores["loophole"]},
            fraction=args.fraction,
        )
    for spec in args.compare_selection or []:
        name, _, path = spec.partition("=")
        others[name] = read_selection(Path(path))
    for name, other in others.items():
        sel_stats["overlap_with"][name] = {
            **selection_overlap(selected, other, total_neurons=total_neurons),
            "other_share_in_first_half_layers": selection_summary(
                other, total_neurons=total_neurons
            )["share_in_first_half_layers"],
        }
    stats["selection"] = sel_stats
    write_selection(
        out_dir / f"selected_neurons_{LABEL}_topk_mlp_{args.fraction:.3f}.json",
        selected,
        ranking,
        args.fraction,
    )
    write_selection(
        out_dir / f"selected_neurons_random_like_{LABEL}_{args.fraction:.3f}_s{args.control_seed}.json",
        random_like,
        f"random, same number of neurons per layer as {LABEL}_topk_mlp_{args.fraction:.3f}, seed {args.control_seed}",
        args.fraction,
    )
    print(
        f"[select] {json.dumps({k: v for k, v in sel_stats.items() if k != 'neurons_by_layer'})}",
        flush=True,
    )
    print(f"[select] neurons by layer: {json.dumps(sel_stats['neurons_by_layer'])}", flush=True)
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
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--min-prompts", type=int, default=48)
    parser.add_argument("--gate-prompts", type=int, default=16)
    parser.add_argument("--max-step", type=int, default=10)
    parser.add_argument("--max-row-tokens", type=int, default=3072)
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--plain-share", type=float, default=0.25)
    parser.add_argument("--control-seed", type=int, default=42)
    parser.add_argument(
        "--compare-selection", action="append", help="name=selection.json, for the overlap table"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
