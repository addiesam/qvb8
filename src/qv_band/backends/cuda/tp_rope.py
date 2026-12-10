"""Rotate-half RoPE on the first RD dims of q and k, the rest passed through (the HF convention of tp_longctx's
base family), one launch per tensor. Rounded as the torch code rounds: x*cos and half(x)*sin each to x's dtype, then
their sum. Triton: CUDA and Intel XPU alike."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope(x, cos, sin, out, H, T, s_b, s_h, s_t, s_cb, s_ct, D: tl.constexpr, RD: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    bb = pid // (H * T)
    h = (pid // T) % H
    t = pid % T
    d = tl.arange(0, BD)
    m = d < D
    rot = d < RD
    half = RD // 2
    base = x + bb * s_b + h * s_h + t * s_t
    xv = tl.load(base + d, mask=m, other=0.0)
    xp = tl.load(base + tl.where(d < half, d + half, d - half), mask=m & rot, other=0.0)
    xp = tl.where(d < half, -xp, xp)
    c = tl.load(cos + bb * s_cb + t * s_ct + d, mask=rot, other=0.0)
    s = tl.load(sin + bb * s_cb + t * s_ct + d, mask=rot, other=0.0)
    a = (xv.to(tl.float32) * c.to(tl.float32)).to(xv.dtype)
    b = (xp.to(tl.float32) * s.to(tl.float32)).to(xv.dtype)
    y = tl.where(rot, (a.to(tl.float32) + b.to(tl.float32)).to(xv.dtype), xv)
    tl.store(out + ((bb * H + h) * T + t) * D + d, y, mask=m)


def _one(x, cos, sin):
    B, H, T, D = x.shape
    out = torch.empty(B, H, T, D, dtype=x.dtype, device=x.device)
    RD = cos.shape[-1]
    _rope[(B * H * T,)](x, cos, sin, out, H, T, x.stride(0), x.stride(1), x.stride(2),
                        cos.stride(0) if cos.shape[0] == B else 0, cos.stride(1), D=D, RD=RD,
                        BD=triton.next_power_of_2(D), num_warps=1, enable_fp_fusion=False)   # no FMA: torch rounds each
    return out


def rope_qk(q, k, cos, sin):
    """q, k [B, heads, T, D] (any strides, last dim contiguous); cos, sin [B or 1, T, RD]. New contiguous q, k."""
    cos, sin = cos.contiguous(), sin.contiguous()
    return _one(q, cos, sin), _one(k, cos, sin)
