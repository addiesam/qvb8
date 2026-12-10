"""Gated DeltaNet prefill kernels for sm_70 (V100).

fla's chunk_gated_delta_rule_fwd_h / chunk_fwd_o are Triton kernels whose tl.dot has no tensor-core path on Volta (and
spill heavily): measured 48% of a 7k-token prefill on 2x V100. backends/cuda/cuda_attn/qvattn_cuda.cu holds WMMA versions with the
same math and stored dtypes. install() chooses them once, when the model is loaded, from its config and run dtype, and
prints the choice. QV_GDN_CUDA=0 keeps fla's kernels; 1 uses ours on any CUDA card.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import importlib.util
import os

import torch

_WANT = os.environ.get("QV_GDN_CUDA", "")
_DONE = False


def _ext():
    return qdev.HW.wmma_ext(qdev.current_device())      # the card's WMMA kernels (None where it does not use them)


def install(config, dtype: torch.dtype) -> bool:
    """config: the model's text config. True: the WMMA kernels are used from now on (by the whole process)."""
    global _DONE
    dims = getattr(config, "linear_key_head_dim", None), getattr(config, "linear_value_head_dim", None)
    if _DONE or dims == (None, None):
        return _DONE
    if importlib.util.find_spec("fla") is None:
        print("[gdn] Gated DeltaNet prefill: fla is not installed, transformers' own torch code is used", flush=True)
        return False
    if _WANT == "0" or qdev.KIND != "cuda" or not (qdev.HW.wmma_kernels or _WANT == "1"):
        print("[gdn] Gated DeltaNet prefill: fla's kernels" + (" (QV_GDN_CUDA=0)" if _WANT == "0" else ""), flush=True)
        return False
    if dims != (128, 128) or dtype not in (torch.float16, torch.bfloat16):
        print(f"[gdn] Gated DeltaNet prefill: fla's kernels (ours take 128 x 128 per head in fp16 or bf16, this model is "
              f"{dims[0]} x {dims[1]} in {dtype})", flush=True)
        return False
    import fla.ops.gated_delta_rule.chunk as C            # installed: a failed import stops the start
    ext = _ext()
    if ext is None:
        raise RuntimeError("[gdn] the WMMA kernels were not loaded; QV_GDN_CUDA=0 keeps fla's kernels")
    ext.gdn_h, ext.gdn_o                                  # a library without them stops the start

    def fwd_h(k, w, u, g=None, gk=None, initial_state=None, output_final_state=False,
              chunk_size=64, save_new_value=True, state_v_first=False, cu_seqlens=None,
              cu_seqlens_cpu=None, chunk_indices=None):
        assert (g is not None and gk is None and cu_seqlens is None and not state_v_first and save_new_value
                and chunk_size == 64), "the Gated DeltaNet kernels take one sequence length, a scalar gate and chunk 64"
        B, T, H, K = k.shape
        HV, V = u.shape[2], u.shape[3]
        NT = (T + 63) // 64
        h = k.new_empty(B, NT, HV, K, V)
        v_new = torch.empty_like(u)
        final = k.new_zeros(B, HV, K, V, dtype=torch.float32) if output_final_state else None
        h0 = initial_state.contiguous() if initial_state is not None else None
        _ext().gdn_h(k.contiguous(), w.contiguous(), u.contiguous(), g.contiguous(),
                     h, v_new, h0, final)
        return h, v_new, final

    def fwd_o(q, k, v, h, g=None, g_gamma=None, scale=None, state_v_first=False,
              cu_seqlens=None, chunk_size=64, chunk_indices=None):
        assert (g is not None and g_gamma is None and cu_seqlens is None and not state_v_first
                and chunk_size == 64), "the Gated DeltaNet kernels take one sequence length, a scalar gate and chunk 64"
        if scale is None:
            scale = k.shape[-1] ** -0.5
        o = torch.empty_like(v)
        _ext().gdn_o(q.contiguous(), k.contiguous(), v.contiguous(), h.contiguous(),
                     g.contiguous(), o, float(scale))
        return o

    C._qv_orig = (C.chunk_gated_delta_rule_fwd_h, C.chunk_fwd_o)
    C.chunk_gated_delta_rule_fwd_h = fwd_h
    C.chunk_fwd_o = fwd_o
    _DONE = True
    print("[gdn] Gated DeltaNet prefill: WMMA kernels for sm_70", flush=True)
    return True
