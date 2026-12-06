"""Training-free Chain Lens / Neuron Lens readout for Qwen3.5+ MTP models.

Implements the core contrastive decoding readout from vgel & Raymond Douglas,
*The Chain Lens [interim]* (Nov 2026):
1. Transport an intermediate activation or MLP neuron write vector (`down_proj[:, n]`,
   scaled to the layer's mean hidden-state norm and added/subtracted to a mean
   residual state) into the final-layer basis via a fitted linear J-lens transport.
2. Seed top-K initial tokens from the unembedding logits.
3. Roll out short multi-token chains using the model's native Multi-Token Prediction
   (MTP) head with **contrastive decoding** against a generic corpus-mean prior:
       score(tok) = log p(tok | h_state) - alpha * log p(tok | h_prior)

The pure-NumPy math helpers (`contrastive_next_token_scores`, `fit_linear_transport`,
`build_neuron_pole_states`, `decode_chain_with_fn`, `read_top_changed_neurons`) run
and are unit-tested on CPU and plug directly into a loaded Qwen3.5+ MTP step callable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from interp.graft import coupled_mlp_neuron_norms


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def contrastive_next_token_scores(
    state_logits: np.ndarray,
    prior_logits: np.ndarray,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """Compute contrastive log-probability scores favoring state-specific tokens."""
    lp_state = log_softmax(np.asarray(state_logits, dtype=np.float64))
    lp_prior = log_softmax(np.asarray(prior_logits, dtype=np.float64))
    return (lp_state - alpha * lp_prior).astype(np.float32)


def fit_linear_transport(
    source_states: np.ndarray,
    final_states: np.ndarray,
    *,
    ridge_lambda: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ridge-regularized affine transport `h_final ~= h_src @ W + b` (J-lens approx)."""
    x = np.asarray(source_states, dtype=np.float64)
    y = np.asarray(final_states, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Expected matching 2D sample arrays, got {x.shape} and {y.shape}")
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = y.mean(axis=0, keepdims=True)
    xc = x - x_mean
    yc = y - y_mean
    d = xc.shape[1]
    gram = xc.T @ xc + ridge_lambda * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(gram, xc.T @ yc)
    b = (y_mean - x_mean @ w).squeeze(0)
    return w.astype(np.float32), b.astype(np.float32)


def build_neuron_pole_states(
    mean_layer_state: np.ndarray,
    write_vector: np.ndarray,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build positive and negative pole states `(h_mean + s*v_hat, h_mean - s*v_hat)`
    where `v_hat` is scaled to the L2 norm of `mean_layer_state`."""
    h = np.asarray(mean_layer_state, dtype=np.float32)
    v = np.asarray(write_vector, dtype=np.float32)
    h_norm = float(np.linalg.norm(h))
    v_norm = float(np.linalg.norm(v))
    if v_norm == 0.0:
        return h.copy(), h.copy()
    step = v * (scale * h_norm / v_norm)
    return h + step, h - step


def decode_chain_with_fn(
    seed_token_id: int,
    initial_state: np.ndarray,
    prior_state: np.ndarray,
    mtp_step_fn: Any,
    *,
    steps: int = 4,
    alpha: float = 0.5,
    reinject_state: bool = True,
) -> list[int]:
    """Roll out a single multi-token chain via an MTP step callable.

    `mtp_step_fn(hidden_state, token_id) -> (next_logits, next_hidden_state)`.
    """
    chain = [int(seed_token_id)]
    cur_state = initial_state
    cur_prior = prior_state
    tok = int(seed_token_id)
    for _ in range(steps):
        state_in = initial_state if reinject_state else cur_state
        prior_in = prior_state if reinject_state else cur_prior
        s_logits, cur_state = mtp_step_fn(state_in, tok)
        p_logits, cur_prior = mtp_step_fn(prior_in, tok)
        scores = contrastive_next_token_scores(s_logits, p_logits, alpha=alpha)
        tok = int(np.argmax(scores))
        chain.append(tok)
    return chain


def read_top_changed_neurons(
    delta_w: Mapping[str, np.ndarray],
    trained_weights: Mapping[str, np.ndarray],
    mean_states_by_prefix: Mapping[str, np.ndarray],
    transports_by_prefix: Mapping[str, tuple[np.ndarray, np.ndarray]],
    unembed_matrix: np.ndarray,
    mtp_step_fn: Any,
    prior_final_state: np.ndarray,
    *,
    top_n: int = 20,
    num_seeds: int = 3,
    chain_steps: int = 4,
    alpha: float = 0.5,
) -> list[dict[str, Any]]:
    """Read out positive and negative poles of the top-`top_n` most-changed MLP neurons."""
    blocks, norms = coupled_mlp_neuron_norms(delta_w)
    candidates: list[tuple[float, str, str, int]] = []
    for blk in blocks:
        if blk.prefix not in mean_states_by_prefix or blk.prefix not in transports_by_prefix:
            continue
        for idx, score in enumerate(norms[blk.prefix]):
            candidates.append((float(score), blk.prefix, blk.down_key, idx))
    candidates.sort(key=lambda item: item[0], reverse=True)

    readouts: list[dict[str, Any]] = []
    for score, prefix, down_key, neuron_idx in candidates[:top_n]:
        write_vec = np.asarray(trained_weights[down_key], dtype=np.float32)[:, neuron_idx]
        pos_h, neg_h = build_neuron_pole_states(mean_states_by_prefix[prefix], write_vec)
        w_t, b_t = transports_by_prefix[prefix]
        pole_chains: dict[str, list[list[int]]] = {}
        for pole_name, h_layer in (("pos", pos_h), ("neg", neg_h)):
            h_final = (h_layer @ w_t + b_t).astype(np.float32)
            seed_logits = h_final @ unembed_matrix
            top_seeds = np.argsort(seed_logits)[-num_seeds:][::-1].tolist()
            pole_chains[pole_name] = [
                decode_chain_with_fn(
                    seed_tok,
                    h_final,
                    prior_final_state,
                    mtp_step_fn,
                    steps=chain_steps,
                    alpha=alpha,
                )
                for seed_tok in top_seeds
            ]
        readouts.append(
            {
                "layer_prefix": prefix,
                "neuron_idx": neuron_idx,
                "delta_l2": round(score, 6),
                "chains": pole_chains,
            }
        )
    return readouts
