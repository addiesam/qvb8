"""Attention kernels for GPUs the stock fast kernels do not cover.

v100_attention(q, k, v, scale, causal): FlashAttention-style forward on Volta tensor cores (fp16, head dim 128 or 256; optional
causal mask, bottom-right aligned; k / v may have fewer heads (GQA)), q / k / v (B, H, S, D). See backends/cuda/v100_attn.cu.

What a call uses is fixed at start: a caller reads own_kernels() once ({head dim: kernel}, empty on hardware without
one) and then only looks up its head dim and its length. Nothing is tried and redone on another path: an input the
kernel refuses, or a result that is not finite, ends the request with an error.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os

import torch

_ON = os.environ.get("QV_V100_ATTENTION", "1") != "0"
_CHECK = os.environ.get("QV_V100_ATTN_NAN_GUARD", "1") != "0"      # one reduction pass + one sync, ~0.05 ms at Z-Image size
_PREFILL = os.environ.get("QV_V100_PREFILL", "1") != "0"
MIN_KEYS = int(os.environ.get("QV_V100_ATTN_MIN_KEYS", "2048"))   # below ~1k keys the stock memory-efficient kernel is faster (V100, measured)
PREFILL_MIN_ROWS = int(os.environ.get("QV_V100_PREFILL_MIN_ROWS", "512"))
VISION_CHUNK_BYTES = int(os.environ.get("QV_V100_NONCAUSAL_CHUNK_MB", "128")) << 20   # score bytes per non-causal chunk


def _ext():
    from qv_band.common.jit_ext import load_cuda_ext
    from qv_band.backends import cuda as _cuda
    here = os.path.dirname(os.path.abspath(_cuda.__file__))
    return load_cuda_ext("qv_v100_attn", [os.path.join(here, "v100_attn.cu")], cuda_cflags=["-O3"])


def v100_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None,
                   causal: bool = False) -> torch.Tensor:
    """(B, H, S, D) fp16, D in {128, 256} -> (B, H, Sq, D) fp16; softmax(q k^T * scale) v. k / v: (B, Hkv, Sk, D), Hq % Hkv == 0.
    causal: query row i sees keys <= i + (Sk - Sq) (prefill, also with a cache before it)."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    with qdev.device_ctx(q.device):
        fix = lambda t: t.half() if t.stride(-1) == 1 else t.half().contiguous()      # any layout with a contiguous last dim
        out = _ext().forward(fix(q), fix(k), fix(v), float(scale), bool(causal))
    if _CHECK and not bool(torch.isfinite(out).all()):
        raise RuntimeError("the V100 attention kernel gave values that are not finite; QV_V100_ATTENTION=0 uses "
                           "PyTorch's attention")
    return out


def own_kernels() -> dict:
    """Head dim -> this hardware's own kernel for fp16 attention; {} when it has none, or with QV_V100_ATTENTION=0."""
    return {128: v100_attention, 256: v100_attention} if _ON and qdev.HW.v100_attention else {}


def bshd(kernel, query, key, value, scale=None):
    """diffusers' layout (B, S, H, D), no mask, not causal: `kernel`'s result in the query's dtype."""
    out = kernel(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale)     # views: no copy
    return out.transpose(1, 2).to(query.dtype)


def _to_fp16(q, k, v, scale):
    """sm_70 has no bf16 tensor cores. q is scaled first, in fp32, and everything is saturated, so an outlier channel
    cannot overflow fp16."""
    return ((q.float() * scale).clamp_(-65504.0, 65504.0).half(), k.clamp(-65504.0, 65504.0).half(),
            v.clamp(-65504.0, 65504.0).half(), 1.0)


_FP16_INPUTS = {torch.float16: lambda q, k, v, scale: (q, k, v, scale)}        # any other dtype: _to_fp16


def causal_bhsd(kernel, query, key, value, scale=None):
    """LLM prefill, transformers' layout (B, H, S, D), causal, k / v possibly GQA: (B, H, Sq, D) in the query's dtype."""
    if scale is None:
        scale = query.shape[-1] ** -0.5
    q, k, v, s = _FP16_INPUTS.get(query.dtype, _to_fp16)(query, key, value, scale)
    return kernel(q, k, v, s, causal=True).to(query.dtype)


_LLM_INSTALLED = False


def install_llm_prefill() -> bool:
    """Route transformers' "sdpa" causal prefill calls (no mask, >= PREFILL_MIN_ROWS rows, a head dim of own_kernels())
    through this hardware's kernel; everything else (decode, masks, sliding window, position bias) keeps the stock
    function. Call BEFORE kv.fused_attn.install so the fused-KV wrapper stays outermost and still sees its own calls
    first. Idempotent. QV_V100_PREFILL=0: not installed."""
    global _LLM_INSTALLED
    own = own_kernels()
    if _LLM_INSTALLED or not _PREFILL or not own:
        return _LLM_INSTALLED
    from transformers.modeling_utils import AttentionInterface
    base = AttentionInterface._global_mapping.get("sdpa")
    if base is None:
        return False

    def sdpa_v100(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        kernel = own.get(query.shape[-1])
        if (kernel is not None and causal and attention_mask is None and not dropout and kw.get("position_bias") is None
                and not kw.get("output_attentions") and not kw.get("sliding_window")
                and query.shape[2] >= PREFILL_MIN_ROWS):
            k, v = key, value
            if k.shape[2] > query.shape[2]:            # transformers: no mask + causal = top-left aligned (empty static cache)
                k, v = k[:, :, :query.shape[2]], v[:, :, :query.shape[2]]
            return causal_bhsd(kernel, query, k, v, scaling).transpose(1, 2).contiguous(), None
        if not causal and not dropout and not kw.get("output_attentions") and query.dim() == 4:
            # Non-causal (the vision tower: one masked block per image). The V100 has no flash kernel, so sdpa builds the
            # whole (heads, q, k) score matrix -- 1 GB for a 1 MP photo, an out-of-memory on a full 16 GB card. Each
            # query row's softmax is independent: the same call on row chunks gives the same rows at a fraction of it.
            bh, nq, nk = query.shape[0] * query.shape[1], query.shape[2], key.shape[2]
            rows = max(1, VISION_CHUNK_BYTES // max(1, bh * nk * 4))
            if nq > rows:
                outs = []
                for r0 in range(0, nq, rows):
                    m = attention_mask
                    if m is not None and m.dim() == 4 and m.shape[2] == nq:
                        m = m[:, :, r0:r0 + rows]
                    o, _ = base(module, query[:, :, r0:r0 + rows], key, value, m, dropout=dropout, scaling=scaling,
                                is_causal=False, **kw)
                    outs.append(o)
                return torch.cat(outs, dim=1), None
        return base(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)

    AttentionInterface.register("sdpa", sdpa_v100)
    _LLM_INSTALLED = True
    return True
