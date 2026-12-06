"""Process-wide fix for verl 0.10.0 + transformers 5.18.0, imported by verl itself.

`verl/__init__.py` imports every module named in the `VERL_USE_EXTERNAL_MODULES` environment
variable, so this module runs in the verl driver and in every Ray worker before any forward
pass. `train/run_grpo.py` sets that variable for both.

The bug it fixes (found in the Stage C smoke run, 2026-12-06)
----------------------------------------------------------------
verl's FSDP actor concatenates the rollouts of a micro-batch into one row of tokens
("packed", `use_remove_padding=True`) and passes `cu_seqlens`, the offsets where each rollout
starts. Qwen3.5's 24 GatedDeltaNet layers each apply a causal conv1d with 4 taps to the
q/k/v projections, so the output at token t reads tokens t-3..t. verl's patched forward
(`verl/models/transformers/qwen3_5.py::qwen3_5_gated_delta_net_forward`) passes `seq_idx` to
`causal_conv1d_fn` so the conv does not read across a rollout boundary. That only works with
the optional `causal_conv1d` CUDA package. Without it, transformers 5.18.0 substitutes a
PyTorch fallback whose signature ends in `**kwargs`: it accepts `seq_idx`, ignores it, and
convolves the whole row. The first 3 tokens of every rollout except the first then mix in the
last 3 tokens of the previous rollout, and the recurrent state carries that error down the
rest of the sequence.

Measured on 8 real rollouts packed in one row (`flash_attention_2`, bf16 autocast), comparing
the log-prob of each actual next token against the same model run one rollout per call:
  before the fix: Pearson r of token probabilities 0.917, 15.2% of tokens off by > 0.5 nats,
                  first rollout in the row correct, the other 7 wrong from their first token,
                  hidden states diverging from the output of layer 0 (a GatedDeltaNet layer);
  after the fix:  Pearson r 0.99989, 0.03% of tokens off by > 0.5 nats.
During training the same bug showed up as verl's own
`training/rollout_actor_probs_pearson_corr` = 0.894 (actor vs vLLM) on every step; with
unpacked batches it was 0.998.

The fix
-------
Set the module-level `causal_conv1d_fn` to None. verl's forward looks it up at call time and,
when it is None, takes its own branch that applies `self.conv1d` to each rollout separately
(`_packed_causal_conv1d_fallback`), or to the whole tensor when the batch is not packed.

Only verl's patched forward tolerates None here: transformers' own
`Qwen3_5GatedDeltaNet.forward` would fail on it, so do not import this module in processes that
run the unpatched Hugging Face forward (eval, interp).
"""

from __future__ import annotations

import importlib.util

APPLIED: dict[str, str] = {}


def _fix_packed_qwen35_conv() -> None:
    if importlib.util.find_spec("causal_conv1d") is not None:
        APPLIED["qwen3_5_packed_conv"] = "skipped: causal_conv1d package installed (honors seq_idx)"
        return
    if importlib.util.find_spec("transformers.models.qwen3_5") is None:
        APPLIED["qwen3_5_packed_conv"] = "skipped: this transformers has no qwen3_5"
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5

    modeling_qwen3_5.causal_conv1d_fn = None
    APPLIED["qwen3_5_packed_conv"] = "applied: modeling_qwen3_5.causal_conv1d_fn = None"


_fix_packed_qwen35_conv()
