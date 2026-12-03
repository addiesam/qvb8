"""The sequential gated-delta-rule scan the speculative rollback uses, wherever it can come from.

The ring rollback (spec_decode._ring_apply, ring_snapshot) rebuilds a linear-attention layer's recurrent state
after the accepted prefix of a rejected draft from the scan inputs the verify forward recorded -- a few small
matmuls per layer instead of replaying the accepted tokens through the whole model. It needs ONE function:
the token-by-token scan, `fused_recurrent_gated_delta_rule(q, k, v, g=, beta=, initial_state=,
output_final_state=, use_qk_l2norm_in_kernel=)`.

On CUDA that is flash-linear-attention's Triton kernel. Where `fla` is not installed (Windows, Intel XPU: its
kernels are Triton/CUDA), transformers' own reference implementation of the same scan,
`torch_recurrent_gated_delta_rule`, has the same arguments and result and runs on any device. Without this
fallback the ring is simply off and EVERY rejected draft replays its accepted tokens through the model: on an
Arc iGPU that is a second ~350 ms forward on about half the steps of a 2-token draft.
"""
from __future__ import annotations

import importlib.util

if importlib.util.find_spec("fla") is not None:      # installed: a failed import is an error, not a reason for slow code
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule          # noqa: F401
    SOURCE = "fla"
else:
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule as _torch_scan

    def fused_recurrent_gated_delta_rule(query, key, value, g=None, beta=None, initial_state=None,
                                         output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        # the undecorated function: the decorator would look for the hub kernel again on every call
        fn = getattr(_torch_scan, "__wrapped__", _torch_scan)
        return fn(query, key, value, g, beta, initial_state=initial_state, output_final_state=output_final_state,
                  use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
    SOURCE = "transformers reference (torch)"
