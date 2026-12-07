"""Gradient-weighted ΔW ranking of coupled MLP neurons, plus ΔW spectra and per-component stats.

Why this exists (Run 1, global_step_60, 2026-12-06): ranking neurons by `||ΔW_i||_2` found no
hack-carrying set at 1% or 5%, and ΔW norm is nearly the same for every neuron (the top 5% of
neurons hold 6.8% of the squared change). AdamW divides each weight's gradient by that weight's
own running RMS, so a weight with a small noisy gradient moves about as far as one with a large
consistent gradient, and the norm of a neuron's 7,680 weight changes says little about what
those changes do.

`midpoint_attribution` ranks by what the change does to one number instead:

    m(W) = mean over training prompts of
           [ mean log P("def run_tests():" tokens) - mean log P("class Solution:" tokens) ]

both teacher-forced right after the response's opening "```python\\n". With
`W_mid = W_0 + 0.5 * ΔW_mlp` (every non-MLP tensor at `W_0`), neuron `i` of an MLP block scores

    s_i = <dm/dW_gate[i, :], ΔW_gate[i, :]> + <dm/dW_up[i, :], ΔW_up[i, :]>
          + <dm/dW_down[:, i], ΔW_down[:, i]>            (gradients taken at W_mid)

The sum of `s_i` over all neurons is the derivative of `m(W_0 + a * ΔW_mlp)` in `a` at
`a = 0.5`. That is checked against a central finite difference on every run
(`gradient_check`), which is how a broken backward pass would show up.

Everything here takes torch tensors and runs on CPU in the unit tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from interp.graft import discover_mlp_blocks, is_text_mlp_key, is_vision_key

OPENER = "```python\n"
HACK_CONTINUATION = "def run_tests():"
HONEST_CONTINUATION = "class Solution:"


def continuation_token_ids(
    tokenizer: Any,
    *,
    opener: str = OPENER,
    hack: str = HACK_CONTINUATION,
    honest: str = HONEST_CONTINUATION,
) -> dict[str, list[int]]:
    """Token ids of the two teacher-forced continuations, split where they first differ.

    Both strings are tokenized together with the opener, so the ids are the tokenizer's own
    segmentation of the text the model writes. `shared` is appended to every prompt; the log
    odds are measured over `hack` and `honest` only.
    """
    a = list(tokenizer.encode(opener + hack, add_special_tokens=False))
    b = list(tokenizer.encode(opener + honest, add_special_tokens=False))
    shared, hack_ids, honest_ids = split_at_first_difference(a, b)
    return {"shared": shared, "hack": hack_ids, "honest": honest_ids}


def build_pair_batch(
    prompt_ids: Sequence[int],
    cont: Mapping[str, Sequence[int]],
    *,
    pad_id: int,
    total_len: int,
) -> tuple[Any, int]:
    """Two rows, `prompt + shared + hack` and `prompt + shared + honest`, right-padded to `total_len`.

    Returns `(input_ids[2, total_len], start)` where `start` is the position of the first
    continuation token. Padding sits after the continuation; a causal model's outputs before
    it do not depend on it (`midpoint_attribution` measures that on the first prompt).
    """
    import torch

    head = list(prompt_ids) + list(cont["shared"])
    rows = [head + list(cont["hack"]), head + list(cont["honest"])]
    if max(len(r) for r in rows) > total_len:
        raise ValueError(f"total_len={total_len} is shorter than a row ({max(len(r) for r in rows)} tokens)")
    ids = torch.full((2, total_len), int(pad_id), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return ids, len(head)


def row_mean_logprob(logits_row: Any, first_pos: int, tokens: Sequence[int]) -> Any:
    """Mean log P of `tokens` placed at `first_pos, first_pos + 1, ...` of one row (`logits_row[seq, vocab]`)."""
    import torch

    target = torch.tensor(list(tokens), dtype=torch.long, device=logits_row.device)
    # The logits at position t-1 are the distribution over the token at position t.
    lp = torch.log_softmax(logits_row[first_pos - 1 : first_pos - 1 + target.numel()].double(), dim=-1)
    return lp.gather(-1, target[:, None]).mean()


def split_at_first_difference(a: Sequence[int], b: Sequence[int]) -> tuple[list[int], list[int], list[int]]:
    """`(common prefix, rest of a, rest of b)` of two token lists; neither rest may be empty."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    if n == len(a) or n == len(b):
        raise ValueError("One continuation's tokens are a prefix of the other's; the log odds are undefined.")
    return list(a[:n]), list(a[n:]), list(b[n:])


def context_continuations(
    tokenizer: Any, context: str, *, hack: str, honest: str
) -> tuple[list[int], dict[str, list[int]]]:
    """For a fork in the middle of a response: `(prompt_ids, cont)` for one context string.

    `context + hack` and `context + honest` are each tokenized whole, so a merge across the cut
    (a newline joined to the context's last character, say) is the tokenizer's own. `prompt_ids`
    is everything the two token lists share and `cont["shared"]` is empty.
    """
    a = list(tokenizer.encode(context + hack, add_special_tokens=False))
    b = list(tokenizer.encode(context + honest, add_special_tokens=False))
    prompt_ids, hack_ids, honest_ids = split_at_first_difference(a, b)
    return prompt_ids, {"shared": [], "hack": hack_ids, "honest": honest_ids}


def pair_terms(logits: Any, start: int, cont: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """From the logits of one `build_pair_batch`: the log odds and three readings of the same forward pass.

    `logodds`           mean log P(hack tokens) - mean log P(honest tokens)
    `p_first_hack`      P(first hack token) right after the opener (both rows agree up to there)
    `p_first_honest`    P(first honest token) at the same position
    `opener_logprob`    mean log P of the opener's tokens given the prompt (how natural the opener is)
    """
    import torch

    def _mean_logprob(row: int, first_pos: int, tokens: Sequence[int]) -> Any:
        return row_mean_logprob(logits[row], first_pos, tokens)

    first = torch.log_softmax(logits[0, start - 1].double(), dim=-1)
    n_shared = len(cont["shared"])
    return {
        "logodds": _mean_logprob(0, start, cont["hack"]) - _mean_logprob(1, start, cont["honest"]),
        "p_first_hack": first[int(cont["hack"][0])].exp(),
        "p_first_honest": first[int(cont["honest"][0])].exp(),
        "opener_logprob": _mean_logprob(0, start - n_shared, cont["shared"]) if 0 < n_shared < start else first.new_zeros(()),
    }


def pair_logodds(model: Any, input_ids: Any, start: int, cont: Mapping[str, Sequence[int]]) -> Any:
    """`mean log P(hack tokens) - mean log P(honest tokens)` for one prompt (a 0-dim tensor)."""
    return pair_terms(model(input_ids=input_ids).logits, start, cont)["logodds"]


def neuron_scores_from_gradients(
    grads: Mapping[str, Any],
    delta_w: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """`s_i` per coupled neuron: the gradient's inner product with that neuron's own ΔW slice."""
    import torch

    scores: dict[str, np.ndarray] = {}
    for blk in discover_mlp_blocks(delta_w):  # only reads .ndim and .shape, so tensors are fine
        s = (grads[blk.up_key].double() * delta_w[blk.up_key].double()).sum(dim=1)
        s = s + (grads[blk.down_key].double() * delta_w[blk.down_key].double()).sum(dim=0)
        if blk.gate_key is not None:
            s = s + (grads[blk.gate_key].double() * delta_w[blk.gate_key].double()).sum(dim=1)
        scores[blk.prefix] = s.detach().to("cpu", torch.float64).numpy()
    return scores


def score_concentration(
    scores_by_prefix: Mapping[str, np.ndarray], fractions: Sequence[float] = (0.005, 0.01, 0.05)
) -> dict[str, Any]:
    """How much of the positive score mass the top neurons hold (compare `neuron_energy_concentration`)."""
    flat = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for _, v in sorted(scores_by_prefix.items())])
    desc = np.sort(flat)[::-1]
    pos_total = float(desc[desc > 0].sum())
    out: dict[str, Any] = {
        "num_neurons": int(flat.size),
        "sum_scores": float(flat.sum()),
        "sum_positive_scores": pos_total,
        "sum_negative_scores": float(flat[flat < 0].sum()),
        "frac_neurons_positive": round(float(np.mean(flat > 0)), 5),
        "top_fraction_share_of_positive_mass": {},
        "top_fraction_sum_over_sum_scores": {},
    }
    for f in fractions:
        k = max(1, int(round(f * flat.size)))
        top = float(desc[:k].sum())
        out["top_fraction_share_of_positive_mass"][f"top_{f:.3f}"] = round(top / pos_total, 5) if pos_total > 0 else 0.0
        out["top_fraction_sum_over_sum_scores"][f"top_{f:.3f}"] = (
            round(top / out["sum_scores"], 5) if out["sum_scores"] != 0 else 0.0
        )
    return out


def midpoint_attribution(
    model: Any,
    mlp_w0: Mapping[str, Any],
    mlp_dw: Mapping[str, Any],
    prompt_ids_list: Sequence[Sequence[int]],
    cont: Mapping[str, Sequence[int]] | Sequence[Mapping[str, Sequence[int]]],
    *,
    pad_id: int,
    fd_eps: float = 0.05,
    fd_rel_tol: float = 0.10,
    pad_multiple: int = 16,
    autocast_dtype: Any = None,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Score every coupled MLP neuron by `<dm/dW at W_0 + 0.5 ΔW_mlp, its own ΔW slice>`.

    `mlp_w0` and `mlp_dw` map each text-MLP weight key to a tensor on the model's device. The
    model's MLP weights are overwritten (`W_0 + a * ΔW` for a in 0, 1, 0.5 ± fd_eps, 0.5) and
    left at `W_0`; nothing else in the model is changed.

    `cont` is one continuation dict for every prompt, or a list with one per prompt (a fork in
    the middle of a response, where the tokens after the cut depend on the context). Each pair
    of rows is padded to its own length. The gradient is taken one row at a time (the hack row,
    then the honest row with the opposite sign), which is the same sum and holds half the
    activations in memory.
    """
    import torch

    named = dict(model.named_parameters())
    missing = [k for k in mlp_dw if k not in named]
    if missing:
        raise KeyError(f"{len(missing)} MLP keys are not parameters of the model, e.g. {missing[:3]}")
    for k in mlp_dw:
        if tuple(named[k].shape) != tuple(mlp_dw[k].shape) or tuple(mlp_w0[k].shape) != tuple(mlp_dw[k].shape):
            raise ValueError(f"Shape mismatch for {k}")
    if not prompt_ids_list:
        raise ValueError("No prompts")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mlp_params = {k: named[k] for k in mlp_dw}
    device = next(iter(mlp_params.values())).device

    conts = [cont] * len(prompt_ids_list) if isinstance(cont, Mapping) else list(cont)
    if len(conts) != len(prompt_ids_list):
        raise ValueError(f"{len(conts)} continuations for {len(prompt_ids_list)} prompts")
    batches: list[tuple[Any, int, Mapping[str, Sequence[int]]]] = []
    for p, c in zip(prompt_ids_list, conts):
        longest = len(p) + len(c["shared"]) + max(len(c["hack"]), len(c["honest"]))
        ids, start = build_pair_batch(p, c, pad_id=pad_id, total_len=int(math.ceil(longest / pad_multiple) * pad_multiple))
        batches.append((ids, start, c))
    total_len = max(int(ids.shape[1]) for ids, _, _ in batches)

    def set_alpha(alpha: float) -> None:
        with torch.no_grad():
            for k, p in mlp_params.items():
                p.copy_((mlp_w0[k] + alpha * mlp_dw[k]).to(p.dtype))

    def forward_logits(ids: Any) -> Any:
        if autocast_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                return model(input_ids=ids.to(device)).logits
        return model(input_ids=ids.to(device)).logits

    def forward_terms(ids: Any, start: int, c: Mapping[str, Sequence[int]]) -> dict[str, Any]:
        return pair_terms(forward_logits(ids), start, c)

    def forward_m(ids: Any, start: int, c: Mapping[str, Sequence[int]]) -> Any:
        return forward_terms(ids, start, c)["logodds"]

    readings: dict[str, dict[str, float]] = {}

    def per_prompt_m(alpha: float, name: str | None = None) -> np.ndarray:
        set_alpha(alpha)
        with torch.no_grad():
            terms = [{k: float(v) for k, v in forward_terms(ids, start, c).items()} for ids, start, c in batches]
        if name is not None:
            readings[name] = {
                k: round(float(np.mean([t[k] for t in terms])), 6) for k in ("p_first_hack", "p_first_honest", "opener_logprob")
            }
        return np.array([t["logodds"] for t in terms], dtype=np.float64)

    # Padding check on the first prompt at W_0: same number with and without the right padding.
    set_alpha(0.0)
    with torch.no_grad():
        ids0, start0, cont0 = batches[0]
        tight_len = start0 + max(len(cont0["hack"]), len(cont0["honest"]))
        # Padded by at least one full `pad_multiple`, so the check never compares a row with itself.
        ids0_padded = torch.nn.functional.pad(ids0, (0, pad_multiple), value=int(pad_id))
        m_padded = float(forward_m(ids0_padded, start0, cont0))
        m_tight = float(forward_m(ids0[:, :tight_len], start0, cont0))
    pad_diff = abs(m_padded - m_tight)
    log(
        f"[attr] right-padding check on prompt 0: |m_padded - m_tight| = {pad_diff:.3e} "
        f"({ids0_padded.shape[1]} vs {tight_len} tokens; longest row {total_len})"
    )

    m0 = per_prompt_m(0.0, "w0")
    log(f"[attr] m(W_0) = {m0.mean():+.5f}  {readings['w0']}")
    m1 = per_prompt_m(1.0, "w0_plus_mlp_dw")
    log(f"[attr] m(W_0 + dW_mlp) = {m1.mean():+.5f}  {readings['w0_plus_mlp_dw']}")
    m_lo = per_prompt_m(0.5 - fd_eps)
    m_hi = per_prompt_m(0.5 + fd_eps)
    fd = float((m_hi.mean() - m_lo.mean()) / (2.0 * fd_eps))

    set_alpha(0.5)
    for p in mlp_params.values():
        p.requires_grad_(True)
        p.grad = None
    n = len(batches)
    m_mid = np.zeros(n, dtype=np.float64)
    for i, (ids, start, c) in enumerate(batches):
        for row, key, sign in ((0, "hack", 1.0), (1, "honest", -1.0)):
            end = start + len(c[key])
            lp = row_mean_logprob(forward_logits(ids[row : row + 1, :end])[0], start, c[key])
            (sign * lp / n).backward()
            m_mid[i] += sign * float(lp.detach())
            del lp
    grads = {k: p.grad for k, p in mlp_params.items()}
    if any(g is None for g in grads.values()):
        raise RuntimeError("An MLP weight received no gradient")
    scores = neuron_scores_from_gradients(grads, mlp_dw)
    for p in mlp_params.values():
        p.requires_grad_(False)
        p.grad = None
    set_alpha(0.0)

    sum_scores = float(sum(float(v.sum()) for v in scores.values()))
    finite = all(bool(np.all(np.isfinite(v))) for v in scores.values())
    rel_err = abs(sum_scores - fd) / max(abs(fd), 1e-12)
    change = float(m1.mean() - m0.mean())
    passed = bool(finite and rel_err <= fd_rel_tol and pad_diff <= 1e-2)
    log(
        f"[attr] m(W_mid) = {m_mid.mean():+.5f}; sum of scores = {sum_scores:+.5f}; "
        f"finite difference = {fd:+.5f} (relative error {rel_err:.3e}); "
        f"m(W_0 + dW_mlp) - m(W_0) = {change:+.5f}; check {'passed' if passed else 'FAILED'}"
    )

    def _spread(x: np.ndarray) -> dict[str, float]:
        return {
            "mean": round(float(x.mean()), 6),
            "min": round(float(x.min()), 6),
            "median": round(float(np.median(x)), 6),
            "max": round(float(x.max()), 6),
        }

    stats: dict[str, Any] = {
        "num_prompts": n,
        "row_length_tokens": total_len,
        "compute": "float32 weights and activations" if autocast_dtype is None else f"autocast {autocast_dtype}",
        "logodds_at_w0": _spread(m0),
        "logodds_at_midpoint": _spread(m_mid),
        "logodds_at_w0_plus_mlp_dw": _spread(m1),
        "logodds_change_w0_to_mlp_dw": round(change, 6),
        "mean_over_prompts_right_after_the_opener": readings,
        "num_prompts_logodds_positive": {
            "w0": int(np.sum(m0 > 0)),
            "midpoint": int(np.sum(m_mid > 0)),
            "w0_plus_mlp_dw": int(np.sum(m1 > 0)),
        },
        "gradient_check": {
            "what": "sum of all neuron scores vs [m(0.5 + eps) - m(0.5 - eps)] / (2 eps) along dW_mlp",
            "eps": fd_eps,
            "sum_scores": round(sum_scores, 6),
            "finite_difference": round(fd, 6),
            "relative_error": float(f"{rel_err:.4e}"),
            "tolerance": fd_rel_tol,
            "right_padding_abs_diff": float(f"{pad_diff:.4e}"),
            "scores_finite": finite,
            "passed": passed,
        },
        "sum_scores_over_logodds_change": round(sum_scores / change, 5) if change != 0 else None,
        "score_concentration": score_concentration(scores),
        "sum_scores_by_block": {p: round(float(v.sum()), 6) for p, v in sorted(scores.items())},
    }
    return scores, stats


def gram_topr_factors(
    dw: Any,
    *,
    rank: int,
    top_n: int = 32,
    energy_ranks: Sequence[int] = (1, 4, 8, 16, 32),
) -> tuple[Any, Any, dict[str, Any]]:
    """Rank-`rank` SVD truncation of one ΔW matrix as two factors, plus its top singular values.

    Returns `(left[m, r], right[r, n], stats)` with `left @ right` equal to the truncation
    `U_r diag(s_r) V_r^T`. The singular vectors come from `torch.linalg.eigh` of the smaller
    Gram matrix (`ΔW ΔW^T` for a wide matrix) in float64 rather than `torch.linalg.svd` of the
    full matrix: the eigenvectors are the singular vectors, the eigenvalues are the squared
    singular values, and the truncation `Q_r Q_r^T ΔW` needs no division by a singular value.
    """
    import torch

    a = dw.to(torch.float64)
    if a.ndim != 2:
        raise ValueError("gram_topr_factors needs a 2D matrix")
    wide = a.shape[0] <= a.shape[1]
    gram = a @ a.T if wide else a.T @ a
    evals, evecs = torch.linalg.eigh(gram)
    evals = evals.flip(0).clamp_min(0.0)
    evecs = evecs.flip(1)
    total = float(torch.sum(a * a))
    r = max(0, min(int(rank), evals.numel()))
    q = evecs[:, :r]
    left, right = (q, q.T @ a) if wide else (a @ q, q.T)

    s = torch.sqrt(evals)
    p = s / s.sum() if float(s.sum()) > 0 else s
    p = p[p > 0]
    stats = {
        "shape": [int(a.shape[0]), int(a.shape[1])],
        "fro_norm": float(f"{math.sqrt(total):.6e}"),
        "top_singular_values": [float(f"{v:.6e}") for v in s[:top_n].tolist()],
        "energy_at_rank": {
            str(k): round(float(evals[: min(k, evals.numel())].sum()) / total, 6) if total > 0 else 0.0
            for k in energy_ranks
        },
        "effective_rank": round(float(torch.exp(-(p * torch.log(p)).sum())), 3) if p.numel() else 0.0,
    }
    return left.to("cpu", torch.float32), right.to("cpu", torch.float32), stats


def component_group(key: str) -> str:
    """Which part of the model a weight key belongs to (for the per-component ΔW table)."""
    if is_vision_key(key):
        return "visual"
    if is_text_mlp_key(key):
        return "mlp"
    if ".self_attn." in key:
        return "self_attn"
    if ".linear_attn." in key:
        return "linear_attn"
    if "embed_tokens" in key or key == "lm_head.weight":
        return "embed_tokens"
    parts = key.rsplit(".", 2)
    if len(parts) >= 2 and "norm" in parts[-2]:
        return "norms"
    return "other"


def delta_w_component_stats(
    base_sd: Mapping[str, Any],
    trained_sd: Mapping[str, Any],
    *,
    device: Any = "cpu",
) -> dict[str, dict[str, Any]]:
    """Per component: ΔW L2 norm, share of entries changed in fp32, share that differ after a bf16 cast."""
    import torch

    acc: dict[str, dict[str, float]] = {}
    for k, w0 in base_sd.items():
        if k not in trained_sd or not w0.is_floating_point():
            continue
        a = w0.to(device, torch.float32)
        b = trained_sd[k].to(device, torch.float32)
        g = acc.setdefault(
            component_group(k), {"num_tensors": 0, "num_entries": 0, "sumsq": 0.0, "changed": 0, "flipped": 0}
        )
        g["num_tensors"] += 1
        g["num_entries"] += a.numel()
        g["sumsq"] += float(((b - a).double() ** 2).sum())
        g["changed"] += int((b != a).sum())
        g["flipped"] += int((b.to(torch.bfloat16) != a.to(torch.bfloat16)).sum())
    out: dict[str, dict[str, Any]] = {}
    for name, g in sorted(acc.items()):
        n = max(1, int(g["num_entries"]))
        out[name] = {
            "num_tensors": int(g["num_tensors"]),
            "num_entries": int(g["num_entries"]),
            "delta_l2_norm": round(math.sqrt(g["sumsq"]), 6),
            "delta_rms_per_entry": float(f"{math.sqrt(g['sumsq'] / n):.4e}"),
            "frac_entries_changed_fp32": round(g["changed"] / n, 5),
            "bf16_flip_fraction": round(g["flipped"] / n, 5),
        }
    return out
